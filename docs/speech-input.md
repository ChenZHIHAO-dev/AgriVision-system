# 语音输入与模型 API 联调

语音模型与鉴权接口已于2026-11-28按用户确认先部署到云端，供本地前端通过API联调；新版界面尚未正式发布。录音用于转成可编辑草稿；该接口不会发送聊天消息、创建病例或调用图像模型。原始录音只用于本次请求处理；框架可能对较大上传使用临时文件，读取后的finally关闭会释放并删除它，不写入病例、长期目录或训练集。

## 安装与模型

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-speech.txt
.venv/Scripts/python.exe scripts/prepare_speech_model.py
```

默认模型目录为 `artifacts/models/speech/sensevoice-small-int8`，可用 `AGRIVISION_SPEECH_MODEL_DIR` 指定。`AGRIVISION_SPEECH_THREADS` 默认2，上限4。模型按首次请求延迟加载，基础 API 在没有可选依赖/模型时仍可启动；meta 会返回不可用原因。

模型来自 [sherpa-onnx 官方 SenseVoice 下载说明](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)，int8 ONNX 权重239,233,841字节（228.15MiB）。下载脚本校验完整压缩包、权重和token清单的固定SHA256，只提取明确名单内的普通文件。它不执行包里的代码。模型姓名/作者及许可保留在本地bundle；授权依据是 [SenseVoiceSmall 官方模型卡](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/README.md) 指定的 [FunASR模型协议](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)，不能把sherpa运行时的Apache许可套到权重上。

## HTTP 协议

`POST /api/speech/transcriptions`，需要管理员Bearer会话，`multipart/form-data` 字段名 `file`。实际支持 WAV / PCM16、单或双声道、8000–48000Hz、0.3–60秒、最多8MiB。仅按文件内容识别格式，文件名不决定解码器。Sherpa内部把输入采样率转换为模型16kHz；不依赖ffmpeg，不承诺MP3/WebM输入。

```json
{
  "text": "小麦叶片发黄，该怎么办？",
  "duration_seconds": 3.5,
  "language": "zh",
  "model": "sensevoice-small-int8",
  "model_version": "2024-07-17-int8",
  "processing_seconds": 0.2
}
```

失败分别为401（未登录）、413（过大）、422（格式/时长/静音/没有文字）、429（共享识别额度或CPU并发已满）、503（模型/依赖不可用）。语音和视觉识别使用同一 `recognition` 并发槽及按账户的分钟额度；语音识别内部另外串行使用同一个ASR实例。登录、资料浏览和meta不占这个CPU槽。

`GET /api/meta` 新增 `speech`：`ready`、`reason`、`model`、`model_version`、`language`、`formats:["wav"]`、`max_duration_seconds:60`、`max_upload_mb:8`、`audio_retention:"request-only"`。客户端应在ready为真时开放录音；线上旧API缺少speech字段时显示尚未启用。

## 本机验收（2026-11-27）

- 语音接口、解析和访问权限相关49项测试通过，覆盖匿名拒绝、不可用状态、实际WAV限制、截断音频、静音、超限、无病例副作用，以及语音与视觉竞争同一CPU槽的真实并发HTTP测试。单元测试不需下载模型。
- 实际SenseVoice CPU/2线程：官方中文5.592秒样例输出“开放时间早上9点至下午5点。”。独立进程首次包含加载2.547秒，后续0.219/0.234秒；进程峰值工作集571.09MiB、第三次识别后345.61MiB。此内存数是独立ASR进程，不代表六个视觉模型加ASR的服务总峰值。
- 本机Windows Huihui合成8.242秒农业句子，实际输出“我家小麦的叶片发黄，还有褐色斑点，胡萝卜和白萝卜应该怎么种植？”，含首次加载2.812秒。合成样例仅用于流程检查，不能据此声称真人、河南口音、户外噪声或农业专名准确率。
- 将公开官方音频重复为55.92秒，整段实际识别4.297秒；出现两处漏“早”，没有把该次结果当作准确率评估。当前保留整段上下文，没有按实时静音切成多个聊天问题。
- 本地回执：`.cache/speech-benchmark.json`、`.cache/speech-functional-results.json`。用户自己的音频不加入这些报告。

网页录音需要安全上下文及麦克风权限；本机localhost适用于联调。小程序/App录音还需对应平台权限与真机验收；云端meta已返回speech.ready=true；小程序与App仍需更新本地构建、录音权限及真机验收，不能把接口可用等同全部手机链路通过。


## 2026-11-28 云端 API 内测

- 实际API源码提交为`ba027ac49ec2addcffdec213f9d6cbf8598ec1ff`，仍保留beta.7版本标识。此提交只含ASR后端、配置模板、测试和说明，没有前端构建或视觉权重变更。既有五作物病害模型与独立作物分类模型的元信息一致；全部原有视觉权重文件状态和metadata哈希均核对未变。
- 仅新增`sherpa-onnx`和`sherpa-onnx-core` 1.12.33；与安装前pip清单对比，已有依赖没有版本漂移。原管理员双密码哈希配置逐字保留。模型包/源码bundle在服务器检查SHA256，并按文件白名单解包；配置和原源码HEAD留有受限备份及失败回退逻辑。
- 云机CPU/2线程真实HTTP：官方5.592秒中文样例首次处理4.501秒、热处理0.954秒；8.242秒合成农业句子处理1.416秒。三次均HTTP200，输出保存在本机回执；合成语音不作真人准确率评价。无身份和无效WAV分别返回401、422。
- 此次测试后的API进程常驻约422.77MiB，峰值645.35MiB；尚未在同一进程同时预热全部视觉网络，因此这不是所有模型合计的最坏峰值。
- 双HTTPS入口的health/meta及匿名拒绝已核验；`https://agriapi.zchenh.xyz`可供本地UI联调。保留原CORS列表后仅增加`http://127.0.0.1:8048`和`http://localhost:8048`，两个来源的预检均通过。公网完整录音→转写→草稿确认链路由本地前端另行记录。
- 正式网页入口文件SHA256保持`1730c9d369dae5a73416bdf458553f1d92fc7f9aa14e8d6c0eaadc1e238ac8cb`。本次未发布新版网页、未上传微信或App。云端API回执在本机`.cache/speech-cloud-report.json`，不记录管理员密码或会话令牌。

本地UI公网联测回执 `output/playwright/voice-cloud-e2e.json`：390px真实页面通过虚拟麦克风录制公开官方中文样例6.608秒，实际请求云端ASR HTTP200、处理1.127秒；识别文本可编辑，确认仅放入草稿，发送消息数为0，测试会话退出。未采集用户真实麦克风。

最终取消逻辑重建后再次测同流程，录音6.784秒/转写1.300秒/HTTP200；文本末尾多出“放”，原始返回保留在同一回执（内含前次结果），不当作准确率通过。
