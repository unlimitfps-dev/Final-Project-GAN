import torch


_EPSILON = 1e-8


def custom_gan_step(
    d_model,
    g_model,
    loss_mode,
    learning_rate_d,
    learning_rate_g,
    real_samples,
    fake_samples,
    p_data_train=None,
    p_fake_train=None,
    delta_real=None,
    delta_fake=None,
    z_samples=None,
    p_z_train=None,
    delta_z=None
):
    """Derive and implement Experiment 6: TripleNeuronD vs TripleNeuronG."""
    if loss_mode == "riemann_sum":
        # TODO: Report: derive Riemann estimates for D's weight/bias parameters
        # (W1, b1, W2, b2), using p_data_train * delta_real and
        # p_fake_train * delta_fake to weight the real and fake terms.
        # TODO: Implement those Riemann discriminator gradients and update D.

        # TODO: Report: derive Riemann estimates for G's weight/bias parameters
        # (W1, b1, W2, b2), propagating the generator loss through D and
        # weighting latent samples by p_z_train * delta_z.
        # TODO: Implement those Riemann generator gradients and update G.
        pass
    elif loss_mode == "monte_carlo":
        # TODO: Report: derive Monte Carlo estimates for D's weight/bias parameters
        # (W1, b1, W2, b2), averaging the real and fake gradients over samples.
        # TODO: Implement those Monte Carlo discriminator gradients and update D.

        # TODO: Report: derive Monte Carlo estimates for G's weight/bias parameters
        # (W1, b1, W2, b2), propagating the averaged generator loss gradient
        # through D using the sampled latent values z_samples.
        # TODO: Implement those Monte Carlo generator gradients and update G.
        pass
