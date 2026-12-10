"""MiMo SFT 的 MTP hard-CE 适配，供本题固定 SkyRL Megatron wrapper 调用。

参数由 wrapper 传入；仅支持本题 TP1/PP1/CP1、无 packing 的监督训练。
对齐 recipe 的 Megatron 0.19.2 非 per-token 分支：预测后续第二个 token，主干、
embedding、输出投影均保留梯度，MTP按microbatch有效token均值；统一norm/clip。
示例：由 launch.sh 启动 SkyRL Tinker，不能单独运行本模块。
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


class NativeMTPCapture:
    """捕获实际 MTP forward 的输出，不重复 forward、不 detach 主干、不切换 eval。"""

    def __init__(self, model):
        from megatron.core.utils import unwrap_model

        self.model = unwrap_model(model)
        if int(self.model.config.mtp_num_layers) != 1:
            raise ValueError('MiMo recipe 必须包含一个 MTP head')
        if self.model.config.mtp_detach_heads or self.model.config.calculate_per_token_loss:
            raise ValueError('本recipe要求MTP全梯度和非per-token Megatron分支')
        self.output = None

    def record(self, module, args, output):
        self.output = output

    def compute_student_hidden_states(self):
        if self.output is None:
            raise RuntimeError('MTP forward 未执行，不能省略辅助训练')
        main, mtp = torch.chunk(self.output, 2, dim=0)
        if main.shape != mtp.shape:
            raise ValueError('MTP hidden shape 不匹配')
        return [mtp]


@contextmanager
def capture_native_mtp(model, enabled):
    if not enabled:
        raise ValueError('本题不允许禁用 MTP 或使用 forward-only 代替训练')
    capture = NativeMTPCapture(model)
    handle = capture.model.mtp.register_forward_hook(capture.record)
    try:
        yield capture
    finally:
        handle.remove()


def project_native_mtp_logits(hidden_states_per_layer, model):
    """保留输出头梯度；不能调用SkyRL decoupled projector的weight.detach()。"""
    weight = model.shared_embedding_or_output_weight() if model.share_embeddings_and_output_weights else None
    logits = []
    for hidden in hidden_states_per_layer:
        projected, _ = model.output_layer(hidden, weight=weight)
        logits.append(projected.transpose(0, 1).contiguous())
    return logits


def mtp_hard_ce(student_logits, sequences, loss_mask):
    """返回当前microbatch的MTP有效token均值；外层使用原生MB/DP平均缩放。

    sequences 包含 Tinker 最后一个 target；loss_mask 对应其末尾 target 位置。
    第 i 个 MTP logit 预测 sequences[i+2]，prompt 和 padding 均不监督。
    FP32 CE 按 token 分块，避免额外复制整个 BF16 vocab logit 到 FP32。
    """
    if len(student_logits) != 1 or loss_mask.ndim != 2 or sequences.ndim != 2:
        raise ValueError('MTP 需要一个 head 和二维 token/mask')
    logits = student_logits[0]
    if logits.shape[:2] != sequences.shape or loss_mask.shape[0] != sequences.shape[0]:
        raise ValueError('MTP logits/token/mask shape 不匹配')
    if loss_mask.shape[1] > sequences.shape[1] - 1:
        raise ValueError('MTP mask 超出 next-token target 范围')
    mask = F.pad(loss_mask > 0, (sequences.shape[1] - loss_mask.shape[1], 0)).float()
    shifted = mask[:, 2:]
    count = shifted.sum().clamp_min(1)
    total = logits.sum() * 0.0
    for start in range(0, sequences.shape[1] - 2, 128):
        end = min(start + 128, sequences.shape[1] - 2)
        scores = logits[:, start:end, :].float()
        labels = sequences[:, start + 2:end + 2]
        ce = F.cross_entropy(scores.reshape(-1, scores.shape[-1]), labels.reshape(-1), reduction='none')
        total = total + (ce.reshape(labels.shape) * shifted[:, start:end]).sum()
    return total / count
