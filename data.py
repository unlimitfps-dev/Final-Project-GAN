import torch


def get_pdf_1d(x, mu, std):
    return (1.0 / (std * (2.0 * torch.pi)**0.5)) * torch.exp(-0.5 * ((x - mu) / std)**2)

class RealDataDistribution:
    """Provides the ground-truth PDF and bounds for 1D double-peak data."""
    def __init__(self):
        self.mu1, self.std1, self.w1 = -3.0, 0.8, 0.5
        self.mu2, self.std2, self.w2 = 3.0, 0.8, 0.5
        self.x_min, self.x_max = -8.0, 8.0

    def get_p_data_1d(self, x):
        return self.w1 * get_pdf_1d(x, self.mu1, self.std1) + \
               self.w2 * get_pdf_1d(x, self.mu2, self.std2)

    def sample_real(self, num_samples):
        choose_first = torch.rand(num_samples) < self.w1 / (self.w1 + self.w2)
        samples_first = torch.randn(num_samples) * self.std1 + self.mu1
        samples_second = torch.randn(num_samples) * self.std2 + self.mu2
        return torch.where(choose_first, samples_first, samples_second)
