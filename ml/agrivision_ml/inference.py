# 单张照片推理和模型包装载入口。服务端复用 Predictor，命令行用它查看模型候选。
import argparse
from contextlib import nullcontext
import json
import math
from io import BytesIO
from pathlib import Path

from PIL import Image
from threading import RLock
import torch

from .model import build_model, preprocessing
from .organ import load_organ_head, unavailable_organ
from .preprocessing.images import decode_rgb
from .model_bundle import prediction_read
from . import model_bundle


# 作物种类识别和某作物的病害分类使用不同的标签表。
CROP_IDENTIFICATION_TASK = "crop_identification"
CROP_REJECTION_LABELS = frozenset({"other", "unknown"})


def candidates_from_probabilities(scores, labels, names=None):
    """The candidate precision and stable label-order ties used by API acceptance."""
    if names is None:
        names = {label: label for label in labels}
    return sorted([{"id": label, "name": names[label], "score": round(scores[i], 6)}
                   for i, label in enumerate(labels)], key=lambda row: row["score"], reverse=True)[:3]


# 把拒识标签换成当前模型输出中的下标，供评估、校准或服务判断明确结果。
def rejection_indices(metadata):
    if "rejection_labels" in metadata:
        labels = metadata["rejection_labels"]
        if (not isinstance(labels, list) or any(not isinstance(label, str) for label in labels)
                or len(set(labels)) != len(labels) or not set(labels) <= set(metadata["labels"])):
            raise ValueError("rejection_labels must be unique labels from this bundle")
        excluded = set(labels)
    elif metadata.get("task") == CROP_IDENTIFICATION_TASK:
        excluded = CROP_REJECTION_LABELS
    else:
        # Older wheat bundles may not contain a crop field. Other disease
        # experts use their own namespace rather than a wheat-only sentinel.
        crop = metadata.get("crop")
        excluded = {"wheat_other"} | ({crop + "_other", crop + "_unknown"} if crop else set())
    return [index for index, label in enumerate(metadata["labels"]) if label in excluded]


# auto 优先使用可用的 CUDA，否则使用 CPU。显式请求 CUDA 时会先确认环境支持。
def select_device(value="auto"):
    value = "cuda" if value == "auto" and torch.cuda.is_available() else ("cpu" if value == "auto" else value)
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment")
    return torch.device(value)


# 模型包需要同一版本的 metadata.json 和 weights.pt。配置决定架构、输出类别顺序和输入大小。
class Predictor:
    def __init__(self, bundle: Path, device="auto", *, allow_experimental_leaf_gate=False, _bundle_read=None):
        if type(allow_experimental_leaf_gate) is not bool:
            raise ValueError("Leaf-gate opt-in must be an explicit boolean")
        read = prediction_read(bundle, _bundle_read)
        metadata = read.metadata
        self.bundle = Path(bundle).resolve()
        bundle = self.bundle
        self._initialize(metadata, device,
                         lambda: torch.load(BytesIO(read.weights_content) if read.identity is not None else bundle / "weights.pt",
                                            map_location="cpu", weights_only=True),
                         allow_experimental_leaf_gate=allow_experimental_leaf_gate)

    @classmethod
    def from_verified_stream(cls, metadata_content, weights_stream, device="cpu", *, allow_experimental_leaf_gate=False):
        """Internal single-load handoff; caller must verify and kernel-seal this stream."""
        if type(metadata_content) is not bytes or not weights_stream.readable() or not weights_stream.seekable():
            raise ValueError('Verified binary seekable stream and immutable metadata required')
        if type(allow_experimental_leaf_gate) is not bool:raise ValueError('Explicit leaf-gate option required')
        metadata=json.loads(metadata_content)
        if metadata.get('ood') is not None:raise ValueError('Sealed stream cannot reopen external OOD inputs')
        instance=cls.__new__(cls);instance.bundle=None
        instance._initialize(metadata,device,
            lambda:torch.load(weights_stream,map_location='cpu',weights_only=True),
            allow_experimental_leaf_gate=allow_experimental_leaf_gate)
        return instance

    @classmethod
    def from_package_bytes(cls, metadata_content: bytes, weights_content: bytes, device="cpu"):
        """Load the caller's verified immutable snapshot without reopening a bundle or sidecar."""
        if type(metadata_content) is not bytes or type(weights_content) is not bytes:
            raise ValueError("Package snapshots must be immutable bytes")
        metadata = json.loads(metadata_content)
        if metadata.get("ood") is not None:
            raise ValueError("Snapshot loading does not admit external OOD inputs")
        instance = cls.__new__(cls)
        instance.bundle = None
        instance._initialize(metadata, device,
                             lambda: torch.load(BytesIO(weights_content), map_location="cpu", weights_only=True),
                             allow_experimental_leaf_gate=False)
        return instance

    def _initialize(self, metadata, device, load_state, *, allow_experimental_leaf_gate):
        self._leaf_gate_runtime = None
        self._inference_lock = RLock()
        self._ood_runtime = None
        self.metadata = metadata
        self.device = select_device(device)
        self.labels = self.metadata["labels"]
        if len(self.labels) < 2:
            raise ValueError("At least two classes are required")
        # 按训练时的类别数重建网络。先在 CPU 读权重，再移到目标设备切换到评估模式。
        # ViT 的位置编码形状与输入尺寸相关；重载使用包内尺寸，只读取本项目 weights.pt。
        self.model = build_model(
            self.metadata["architecture"], len(self.labels), input_size=self.metadata["input_size"],
        )
        state = load_state()
        self._organ_runtime = load_organ_head(self.model, self.metadata, state)
        self.model.load_state_dict(state)
        if allow_experimental_leaf_gate:
            from .leaf_gate import load_leaf_gate
            self._leaf_gate_runtime = load_leaf_gate(self.bundle, self.metadata, state, allow_experimental_leaf_gate=True)
        self.model.to(self.device).eval()
        # 新包从 metadata 还原等比补边方式；历史包缺少 resize 时沿用原来的拉伸规则。
        self.transform = preprocessing(
            self.metadata["input_size"], resize=self.metadata.get("resize", "stretch"),
        )

    # 单张图变成 1×C×H×W 的批次张量，按校准温度计算类别分数，最后返回前 3 个候选。
    @torch.inference_mode()
    def predict(self, path):
        logits, _ = self._forward(path)
        return self._candidates(logits)

    @torch.inference_mode()
    def probabilities(self, path):
        """Every class score in label order, for offline evaluation that keeps the full output."""
        logits, _ = self._forward(path)
        return (logits/float(self.metadata.get('temperature', 1.0))).softmax(1)[0].cpu().tolist()

    @torch.inference_mode()
    def predict_context(self, path):
        """Crop, optional organ and configured OOD evidence from one forward."""
        runtime = getattr(self, "_organ_runtime", None)
        ood_runtime = self._configured_ood()
        layer = runtime.feature_layer if runtime is not None else None
        if ood_runtime is not None and ood_runtime[-1] is not None:
            if layer is not None and layer is not ood_runtime[-1]:
                raise ValueError("Crop organ and OOD must share the final classifier input")
            layer = ood_runtime[-1]
        logits, features = self._forward(path, layer)
        leaf_gate = getattr(self, "_leaf_gate_runtime", None)
        if leaf_gate is not None:
            organ, raw_organ_probabilities = runtime.predict(features, with_probabilities=True)
        else:
            organ = runtime.predict(features) if runtime is not None else unavailable_organ()
        result = {"candidates": self._candidates(logits), **organ}
        if ood_runtime is not None:
            result["ood"] = self._ood_evidence(logits, features, ood_runtime)
        if leaf_gate is not None:
            result.update(leaf_gate.apply(organ, logits, raw_organ_probabilities, result.get("ood")))
        return result

    def _forward(self, path, feature_layer=None):
        # 原始手机照片可能以 EXIF 标记旋转/镜像。与训练、离线评估共用同一解码入口，
        # 不修改原文件；已经规范化的上传图不再发生几何变化。
        # 上传接口传 BytesIO；getvalue 不改变调用方游标，路径调用保持原行为。
        # 已经按统一入口解码（含归档成员与裁剪框）的图片对象直接使用，由调用方负责关闭。
        if isinstance(path, Image.Image):
            tensor = self.transform(path).unsqueeze(0).to(self.device)
        else:
            content = path.getvalue() if isinstance(path, BytesIO) else Path(path).read_bytes()
            with decode_rgb(content) as image:
                tensor = self.transform(image).unsqueeze(0).to(self.device)
        captured = []
        # A temporary hook observes the exact final classifier input without
        # another backbone pass. Serialize forwards sharing that hook.
        with getattr(self, "_inference_lock", nullcontext()):
            handle = feature_layer.register_forward_pre_hook(
                lambda _module, inputs: captured.append(inputs[0].detach())
            ) if feature_layer is not None else None
            try:
                logits = self.model(tensor)
            finally:
                if handle is not None:
                    handle.remove()
        features = None
        if feature_layer is not None:
            if (len(captured) != 1 or captured[0].shape != (1, feature_layer.in_features)):
                raise ValueError("OOD feature layer must run once with a single flat classifier input")
            expected = torch.nn.functional.linear(captured[0], feature_layer.weight, feature_layer.bias)
            if not torch.allclose(logits, expected, rtol=1e-4, atol=1e-5):
                raise ValueError("OOD feature_layer is not the final affine classifier")
            features = captured[0].float().cpu().numpy()
        return logits, features

    def _candidates(self, logits):
        scores = (logits/float(self.metadata.get('temperature',1.0))).softmax(1)[0].cpu().tolist()
        return candidates_from_probabilities(scores, self.labels, self.metadata["label_names"])

    def _load_ood(self):
        from .ood import KNNIndex, ViMScorer

        config = self.metadata["ood"]
        if not isinstance(config, dict) or config.get("schema_version", 1) != 1:
            raise ValueError("Invalid OOD configuration/schema_version")
        method = config.get("method")
        if method not in {"msp", "energy", "knn", "vim"}:
            raise ValueError("Unsupported OOD method")
        if config.get("score_direction", "higher_is_unknown") != "higher_is_unknown":
            raise ValueError("OOD score direction must be higher_is_unknown")
        threshold = config.get("threshold")
        if threshold is not None:
            if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                    or not math.isfinite(threshold) or config.get("calibration_split") != "val"):
                raise ValueError("OOD threshold must be finite and calibrated on val")
        temperature = config.get("temperature", 1.0)
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("OOD temperature must be finite and positive")
        if method in {"knn", "vim"} and temperature != 1.0:
            raise ValueError("Feature OOD methods require raw logits (temperature=1)")
        scorer = layer = None
        if method in {"knn", "vim"}:
            relative = config.get("index_file")
            if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
                raise ValueError("OOD index_file must be relative to the model bundle")
            path = (self.bundle / relative).resolve()
            if not path.is_relative_to(self.bundle):
                raise ValueError("OOD index_file escapes model bundle")
            for file, key in ((path, "index_sha256"), (self.bundle / "weights.pt", "model_weights_sha256")):
                expected = config.get(key)
                if not isinstance(expected, str) or len(expected) != 64:
                    raise ValueError(f"OOD requires {key}")
                actual = model_bundle.artifact_sha256(file)
                if actual != expected:
                    raise ValueError(f"OOD {key} mismatch")
            name = config.get("feature_layer")
            if not isinstance(name, str) or not name:
                raise ValueError("Feature OOD requires an explicit feature_layer")
            try:
                layer = self.model.get_submodule(name)
            except AttributeError as error:
                raise ValueError("OOD feature_layer not found") from error
            if not isinstance(layer, torch.nn.Linear) or layer.out_features != len(self.labels):
                raise ValueError("OOD feature_layer must be the final Linear classifier")
            scorer = KNNIndex.load(path) if method == "knn" else ViMScorer.load(path)
            dimension = scorer.features.shape[1] if method == "knn" else len(scorer.origin)
            if dimension != layer.in_features or (method == "vim" and scorer.num_classes != len(self.labels)):
                raise ValueError("OOD index and classifier dimensions differ")
        return method, temperature, threshold, scorer, layer

    def _configured_ood(self):
        if self.metadata.get("ood") is None:
            return None
        with getattr(self, "_inference_lock", nullcontext()):
            if getattr(self, "_ood_runtime", None) is None:
                self._ood_runtime = self._load_ood()
            return self._ood_runtime

    def _ood_evidence(self, logits, features, runtime):
        from .ood import energy_score, msp_score

        method, temperature, threshold, scorer, _layer = runtime
        if (not isinstance(logits, torch.Tensor) or logits.shape != (1, len(self.labels))
                or not torch.isfinite(logits).all()):
            raise ValueError("OOD needs finite logits matching bundle labels")
        raw = logits.float().cpu().numpy()
        if method in {"msp", "energy"}:
            score = (msp_score if method == "msp" else energy_score)(raw, temperature=temperature)[0]
        else:
            score = scorer.score(features)[0] if method == "knn" else scorer.score(features, raw)[0]
        if not math.isfinite(float(score)):
            raise ValueError("OOD score must be finite")
        return {
            "status": "calibrated" if threshold is not None else "uncalibrated",
            "method": method, "score": float(score), "score_direction": "higher_is_unknown",
            "threshold": threshold, "rejected": None if threshold is None else bool(score > threshold),
        }

    @torch.inference_mode()
    def predict_with_ood(self, path):
        """Optional OOD evidence; old bundles retain their predict() behavior.

        A score without a validation threshold is explicitly uncalibrated.
        Configuration/index errors raise instead of falling back to MSP.
        This does not change any deployment eligibility flag.
        """
        runtime = self._configured_ood()
        if runtime is None:
            return {"candidates": self.predict(path), "ood": {
                "status": "unavailable", "method": None, "score": None,
                "threshold": None, "rejected": None,
            }}
        logits, features = self._forward(path, runtime[-1])
        return {"candidates": self._candidates(logits),
                "ood": self._ood_evidence(logits, features, runtime)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect candidate scores from a local model bundle")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    predictor = Predictor(args.bundle, args.device)
    metadata = predictor.metadata
    # 命令行输出候选和模型状态，方便核对标签及版本。是否接受为明确结果由上层流程判断。
    print(json.dumps({
        "mode": "candidate_preview",
        "model_version": metadata["version"],
        "architecture": metadata["architecture"],
        "device": str(predictor.device),
        "validated": metadata.get("validated", False),
        "development_only": metadata.get("development_only", False),
        "candidates": predictor.predict(args.image),
    }, ensure_ascii=False, indent=2))
