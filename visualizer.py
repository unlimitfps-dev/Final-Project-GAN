import torch
import matplotlib.pyplot as plt
import numpy as np


def plot_gan_curves(x_smooth, p_data_smooth, p_g_smooth, d_model, title, filename=None):
    plt.figure(figsize=(10, 6))
    with torch.no_grad():
        d_smooth = d_model(x_smooth)

    plt.plot(x_smooth.numpy(), p_data_smooth.numpy(), 'g-', label='p data Real', linewidth=2)
    if torch.sum(p_g_smooth) > 0:
        plt.plot(x_smooth.numpy(), p_g_smooth.numpy(), 'r-', label='p g Fake', linewidth=2)
    plt.plot(x_smooth.numpy(), d_smooth.numpy(), 'b--', label='D of x Trained Model', linewidth=2)
    plt.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
    plt.fill_between(x_smooth.numpy(), 0, d_smooth.numpy(), color='blue', alpha=0.1)
    plt.title(title)
    plt.ylim(-0.05, 1.1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    if filename:
        plt.savefig(filename)
        print("Image exported successfully")
    plt.close()


def plot_gan_curves_approx(x_smooth, p_data_smooth, g_model, d_model, title, filename=None):
    plt.figure(figsize=(10, 6))
    with torch.no_grad():
        d_smooth = d_model(x_smooth)
        fake_samples = g_model.sample_fake(3000).numpy()

    x_np = x_smooth.numpy()
    p_data_np = p_data_smooth.numpy()
    d_np = d_smooth.numpy()
    x_min, x_max = float(x_np.min()), float(x_np.max())

    plt.plot(x_np, p_data_np, 'g-', label='p_data Real (PDF)', linewidth=2)

    bins_count = 60
    counts, bin_edges = np.histogram(fake_samples, bins=bins_count, range=[x_min, x_max])
    bin_width = (x_max - x_min) / bins_count
    densities = counts / (len(fake_samples) * bin_width)

    in_range_mask = (fake_samples >= x_min) & (fake_samples <= x_max)
    valid_samples = fake_samples[in_range_mask]
    bin_indices = np.clip(np.digitize(valid_samples, bin_edges) - 1, 0, bins_count - 1)
    fake_densities = densities[bin_indices]

    plt.scatter(
        valid_samples,
        fake_densities,
        color='red',
        alpha=0.25,
        s=8,
        label='p_g Fake (Estimated Density)'
    )

    plt.plot(x_np, d_np, 'b--', label='D(x) Discriminator', linewidth=2)
    plt.axhline(0.5, color='black', linewidth=0.8, linestyle=':')
    plt.fill_between(x_np, 0, d_np, color='blue', alpha=0.1)

    y_max = max(1.1, float(p_data_np.max()) * 1.15)
    plt.title(title + " (Discrete Point-Density Approximation)")
    plt.ylim(-0.05, y_max)
    plt.xlim(x_min, x_max)
    plt.legend()
    plt.grid(True, alpha=0.3)

    if filename:
        plt.savefig(filename)
        print("1D Point-Density Approximation Image exported successfully")
    plt.close()