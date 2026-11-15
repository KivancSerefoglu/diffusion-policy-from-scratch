import math
import torch

class DDPMScheduler:

    def __init__(self, num_train_timesteps = 100, s = 0.008):
        self.num_train_timesteps = num_train_timesteps
        
        
        # Squared-cosine schedule
        steps = torch.arange(
            num_train_timesteps + 1,
            dtype=torch.float64
        )

        t = steps / num_train_timesteps

        alpha_bar = torch.cos(
            ((t + s) / (1 + s)) * math.pi / 2
        ) ** 2

        alpha_bar = alpha_bar / alpha_bar[0]

        # Convert cumulative alphas into individual betas
        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        betas = betas.clamp(min=0.0001, max=0.999)

        self.betas = betas.float()
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        print(self.alpha_bars)

    def add_noise(self, clean_actions, noise, timesteps):
        """
        clean_actions: [B, Tp, action_dim]
        noise:         [B, Tp, action_dim]
        timesteps:     [B]

        Returns noisy actions.
        """
        alpha_bars = self.alpha_bars.to(clean_actions.device)

        alpha_bar = alpha_bars[timesteps].view(-1, 1, 1)

        noisy_actions = (
            alpha_bar.sqrt() * clean_actions
            + (1 - alpha_bar).sqrt() * noise
        )

        return noisy_actions

    def step(self, predicted_noise, timestep, noisy_actions):
        """
        One DDPM reverse step: x_t -> x_(t-1).

        timestep is an integer, counting down from T-1 to 0.
        """
        device = noisy_actions.device

        betas = self.betas.to(device)
        alphas = self.alphas.to(device)
        alpha_bars = self.alpha_bars.to(device)

        beta_t = betas[timestep]
        alpha_t = alphas[timestep]
        alpha_bar_t = alpha_bars[timestep]

        # DDPM reverse mean
        mean = (
            noisy_actions
            - beta_t / torch.sqrt(1 - alpha_bar_t)
            * predicted_noise
        ) / torch.sqrt(alpha_t)

        if timestep == 0:
            return mean

        alpha_bar_prev = alpha_bars[timestep - 1]

        # Posterior variance
        variance = (
            beta_t
            * (1 - alpha_bar_prev)
            / (1 - alpha_bar_t)
        )

        noise = torch.randn_like(noisy_actions)

        return mean + variance.sqrt() * noise






if __name__ == "__main__":

    scheduler = DDPMScheduler(num_train_timesteps=100)

    # A batch of 4 demonstration samples
    actions = torch.rand(4, 16, 2) * 2 - 1

    # Gaussian noise
    noise = torch.randn_like(actions)

    # Different random timesteps for each sample
    timesteps = torch.tensor([0, 20, 50, 99])

    noisy_actions = scheduler.add_noise(
        actions,
        noise,
        timesteps
    )

    print("Clean actions:", actions.shape)
    print("Noisy actions:", noisy_actions.shape)
    print("Diffusion timesteps:", timesteps)

    assert noisy_actions.shape == (4, 16, 2)
    assert torch.isfinite(noisy_actions).all()

    # Verify the cumulative noise schedule decreases
    assert torch.all(
        scheduler.alpha_bars[1:]
        <= scheduler.alpha_bars[:-1]
    )

    print("DDPM forward diffusion test passed!")
