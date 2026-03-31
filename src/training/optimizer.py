"""MuonAdamW optimizer for LDM"""

import torch
import torch.optim as optim


class MuonAdamW(optim.Optimizer):
    """
    MuonAdamW optimizer - AdamW with Muon momentum fusion.

    Args:
        params: Model parameters
        lr: Learning rate (default: 1e-4)
        betas: (beta1, beta2) momentum parameters (default: (0.9, 0.999))
        eps: Epsilon for numerical stability (default: 1e-8)
        weight_decay: Weight decay coefficient (default: 1e-4)
        muon_momentum: Muon momentum coefficient (default: 0.95)
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        muon_momentum: float = 0.95,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 value: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 value: {betas[1]}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")

        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, muon_momentum=muon_momentum
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError('MuonAdamW does not support sparse gradients')

                state = self.state[p]

                # Initialize state: m (first moment), v (second moment), muon_m (Muon momentum)
                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p.data)
                    state['v'] = torch.zeros_like(p.data)
                    state['muon_m'] = torch.zeros_like(p.data)

                m, v, muon_m = state['m'], state['v'], state['muon_m']
                beta1, beta2 = group['betas']
                muon_momentum = group['muon_momentum']
                state['step'] += 1

                # 1. Weight decay (AdamW style)
                if group['weight_decay'] != 0:
                    p.data.mul_(1 - group['lr'] * group['weight_decay'])

                # 2. Adam first and second moment updates
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # 3. Bias correction
                bias_correction1 = torch.tensor(1 - beta1 ** state['step'], dtype=p.dtype, device=p.device)
                bias_correction2 = torch.tensor(1 - beta2 ** state['step'], dtype=p.dtype, device=p.device)
                step_size = group['lr'] * torch.sqrt(bias_correction2) / bias_correction1

                # 4. Muon momentum update
                muon_m.mul_(muon_momentum).addcdiv_(m, torch.sqrt(v) + group['eps'], value=1 - muon_momentum)

                # 5. Parameter update
                p.data.add_(muon_m, alpha=-step_size)

        return loss
