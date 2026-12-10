"""Megatron动态microbatch的VPP对齐和逐datum输出顺序恢复，无模型依赖。

输入为SkyRL token iterator或逐microbatch输出，填充不增加有效样本/梯度。
示例：align_virtual_pipeline(iterator, pipeline_size=2, virtual_size=2)
"""


def align_virtual_pipeline(iterator, pipeline_size, virtual_size):
    """只增加原生零loss padding microbatch，满足交错流水线的PP倍数约束。"""
    if virtual_size is not None:
        if pipeline_size < 1 or virtual_size < 1:
            raise ValueError('invalid pipeline size')
        iterator._num_padding_microbatches += (-len(iterator)) % pipeline_size


def restore_datum_order(outputs, groups, padded_batch_size, microbatch_count, datum_count):
    """丢弃纯padding并逆置bin packing；不把重排后的logprobs返回给错误的datum。"""
    if len(outputs) != microbatch_count * padded_batch_size:
        raise ValueError('microbatch output count mismatch')
    restored = [None] * datum_count
    for micro_index, indices in enumerate(groups):
        for offset, original_index in enumerate(indices):
            if not 0 <= original_index < datum_count or restored[original_index] is not None:
                raise ValueError('invalid or duplicate microbatch index')
            restored[original_index] = outputs[micro_index * padded_batch_size + offset]
    if any(item is None for item in restored):
        raise ValueError('missing datum output after microbatch reorder')
    return restored
