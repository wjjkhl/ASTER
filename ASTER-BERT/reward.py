import torch


class TIDR_V2:

    def __init__(self, w_task, w_efficiency, total_layers, skip_penalty_weight=0.0):
        self.w_task = w_task
        self.w_efficiency = w_efficiency
        self.total_layers = total_layers
        self.skip_penalty_weight = skip_penalty_weight

    def compute_reward(self, final_prediction_correct, l_curr, l_next, step_t, total_steps):
        active = step_t < total_steps
        distance = (l_next - l_curr).float().clamp_min(0)
        fraction = distance / self.total_layers
        time_decay = (total_steps - step_t).float() / total_steps.clamp_min(1)
        omega_t = time_decay * torch.sigmoid(fraction)
        is_final_step = step_t == total_steps - 1
        task_reward = (2 * final_prediction_correct.float() - 1) * is_final_step
        efficiency_reward = torch.log1p(distance)
        skip_penalty = fraction.square()
        total_reward = (self.w_task * task_reward * omega_t
                        + self.w_efficiency * efficiency_reward
                        - self.skip_penalty_weight * skip_penalty)
        return total_reward.masked_fill(~active, 0)

    @torch.no_grad()
    def returns(self, path, correct, gamma):
        steps = path.ge(0).sum(1) - 1
        times = torch.arange(path.size(1) - 1, device=path.device)[:, None]
        rewards = self.compute_reward(correct, path[:, :-1].T, path[:, 1:].T, times, steps)
        discounted = torch.zeros_like(rewards)
        running = torch.zeros_like(rewards[0])
        for t in reversed(range(len(rewards))):
            running = rewards[t] + gamma * running
            discounted[t] = running
        return discounted
