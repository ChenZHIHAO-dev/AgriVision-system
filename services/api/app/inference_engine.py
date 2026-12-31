"""Native visual engine. Knowledge, accounts and case persistence stay outside."""
import hashlib
import json
from io import BytesIO
from contextlib import nullcontext

from .auto_routing import routing_decision
from .crops import CROP_NAMES
from .photo_scope import organ_rejection


class NativeInferenceEngine:
    def __init__(self, settings, registry, crop_recognizer):
        self.settings, self.registry, self.crop_recognizer = settings, registry, crop_recognizer
        from .inference_package_guard import NodePackagePins
        self.pins = (NodePackagePins(settings.models, (*CROP_NAMES, 'crop-identification'))
                     if settings.inference_verify_packages else None)

    def predict(self, request):
        with self.pins.context() if self.pins else nullcontext():
            return self._predict(request)

    def _predict(self, request):
        image = request._local_input if request._local_input is not None else BytesIO(request.image_bytes())
        if request.operation == 'crop':
            result = self.crop_recognizer.predict(image)
            return result if isinstance(result, dict) else result.model_dump()
        if not request.automatic:
            rejected = organ_rejection(request.organ)
            if rejected is not None:
                return rejected
        recognition = self.crop_recognizer.predict(image)
        selective = ({'selective_leaf_labels': self.crop_recognizer.selective_leaf_labels()}
                     if self.settings.allow_experimental_leaf_gate else {})
        prediction = routing_decision(recognition, self.registry, override=request.crop_hint,
            label_names=self.crop_recognizer.status().get('label_names', {}),
            expected_crop=request.expected_crop, auto=self.settings.auto_routing,
            organ_override='leaf' if request.leaf_confirmed else None,
            preserve_crop_rejection=request.preserve_crop_rejection, **selective)
        if prediction['status'] == 'route_ready':
            prediction.update(self.registry.predict(prediction['routing']['crop_id'], image), expert_called=True)
            if prediction['routing']['organ_source'] == 'user_confirmed':
                prediction.update(experimental=True, quality_gate_passed=False,
                    validation_scope=('authenticated-admin-field-trial' if request.experimental
                                      else 'owner-local-manual-leaf-trial'))
        if request.experimental:
            prediction.update(experimental=True, field_verified=False)
            if prediction.get('expert_called') is True:
                prediction.update(reference_only=prediction['status'] != 'identified',
                    validation_scope='authenticated-admin-field-trial')
        return prediction

    def health(self):
        with self.pins.context() if self.pins else nullcontext():
            return self._health()

    def _health(self):
        models = self.registry.status()
        metadata_fields = ('task', 'organ', 'version', 'labels', 'label_names', 'threshold',
                           'margin', 'decision_policy', 'ood')
        for row in models:
            raw = self.registry.metadata(row['crop']) if row['ready'] else None
            row['metadata'] = {k: raw[k] for k in metadata_fields if k in raw} if raw else None
            row['model_id'] = row['crop']
            row['sha256'] = self.package_identity(row['crop']) if raw else None
            row['ood_enabled'] = bool(raw and raw.get('ood'))
        crop = self.crop_recognizer.status()
        crop['model_id'] = 'crop-identification'
        crop['sha256'] = self.package_identity('crop-identification') if crop['ready'] else None
        state = {'models': models, 'crop_recognition': crop,
                 'engine_version': self.settings.build_commit or 'native-contract-v1',
                 'auto_routing': self.settings.auto_routing,
                 'leaf_declaration_allowed': self.settings.inference_node_allow_leaf_declaration}
        revision = hashlib.sha256(json.dumps(state, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        return {'schema_version': '1', 'node_revision': revision, **state,
                'supported_crops': [m['crop'] for m in models if m['ready']],
                'experimental': True, 'field_verified': False}

    def package_identity(self, package):
        # Full model/OOD/metadata identity, not a directory name or a weight-size claim.
        folder = (self.settings.models / package).resolve(strict=True)
        if not folder.is_relative_to(self.settings.models.resolve()) or folder.is_symlink():
            raise ValueError('Invalid inference package root')
        values = []
        for file in sorted(folder.rglob('*')):
            if file.is_symlink():
                raise ValueError('Linked inference package member')
            if file.is_file():
                with file.open('rb') as stream:
                    values.append((file.relative_to(folder).as_posix(), hashlib.file_digest(stream, 'sha256').hexdigest()))
        return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


class ModelLabelNamespace:
    """Model-owned label namespace only; no gateway knowledge cards/documents."""
    def __init__(self, root):
        self.root = root

    def get(self, label):
        for path in self.root.glob('*/metadata.json'):
            try:
                metadata = json.loads(path.read_text(encoding='utf8'))
                if label in metadata.get('labels', []) and metadata.get('crop') == path.parent.name:
                    return {'crop': path.parent.name}
            except (OSError, ValueError, TypeError):
                continue
        return None
