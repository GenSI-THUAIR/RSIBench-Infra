"""修正 PP2/VPP 的双向通信配对，保留动态长度、交错调度与训练语义。

参数：由模型 wrapper 传入 Megatron config；无命令行参数。
示例：forward_backward_func(..., **pipeline_schedule_kwargs(config))
"""
from copy import copy

import torch
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator, _p2p_ops
from megatron.core.process_groups_config import ProcessGroupCollection


class TwoStageP2PCommunicator(P2PCommunicator):
    """PP2 的 prev/next 是同一 rank；shape 和 payload 必须采用相同方向顺序。

    固定 MCore 的 batched 路径先 send_prev、再 send_next，却先 recv_prev、
    再 recv_next；PP2 同时交换前后向时会把梯度当成激活。使用原生按 rank
    奇偶排序的 _p2p_ops，并对 shape 交换采用同一路径；只关 payload batching
    不够，因为原生 _communicate_shapes 始终使用上述 batched 顺序。
    """

    def __init__(self, pp_group, config):
        if pp_group.size() != 2 or config.use_ring_exchange_p2p:
            raise ValueError('recipe communicator requires PP2 without ring exchange')
        communication_config = copy(config)
        communication_config.batch_p2p_comm = False
        super().__init__(pp_group, communication_config)

    def _communicate_shapes(self, tensor_send_next, tensor_send_prev, recv_prev, recv_next):
        device = torch.cuda.current_device()
        previous = torch.empty(3, device=device, dtype=torch.int64) if recv_prev else None
        following = torch.empty(3, device=device, dtype=torch.int64) if recv_next else None
        send_previous = (torch.tensor(tensor_send_prev.size(), device=device, dtype=torch.int64)
                         if tensor_send_prev is not None else None)
        send_following = (torch.tensor(tensor_send_next.size(), device=device, dtype=torch.int64)
                          if tensor_send_next is not None else None)
        requests = _p2p_ops(
            tensor_send_prev=send_previous, tensor_recv_prev=previous,
            tensor_send_next=send_following, tensor_recv_next=following,
            group=self.pp_group, prev_pipeline_rank=self.prev_rank, next_pipeline_rank=self.next_rank,
        )
        # shape 张量在所有发送完成前保持存活，且接收完成后才据此分配 payload。
        for request in requests.values():
            request.wait()
        return (previous.tolist() if previous is not None else [0, 0, 0],
                following.tolist() if following is not None else [0, 0, 0])


def pipeline_schedule_kwargs(config):
    """仅 PP2+VPP 注入本题 communicator；沿用同一批原生进程组。"""
    if config.pipeline_model_parallel_size != 2 or not config.virtual_pipeline_model_parallel_size:
        return {}
    groups = ProcessGroupCollection.use_mpu_process_groups(
        required_pgs=['tp', 'cp', 'pp', 'embd', 'pos_embd', 'dp_cp', 'tp_dp_cp'],
    )
    return {'p2p_communicator': TwoStageP2PCommunicator(groups.pp, config), 'pg_collection': groups}
