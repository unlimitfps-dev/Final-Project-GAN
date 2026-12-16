import torch
import torch.optim as optim
import discriminators
import generators
import data
import visualizer
from custom_model_update import custom_gan_step

NUM_SAMPLES = 200
LEARNING_RATE = 0.01

def torch_gan_step(
    d_model,
    g_model,
    optimizer_d,
    optimizer_g,
    loss_mode,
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
    """Run one discriminator update followed by an optional generator update."""
    optimizer_d.zero_grad()
    if loss_mode == "riemann_sum":
        d_loss = discriminators.DiscriminatorLoss.riemann_sum(
            d_model,
            real_samples,
            p_data_train,
            fake_samples,
            p_fake_train,
            delta_real,
            delta_fake
        )
    elif loss_mode == "monte_carlo":
        d_loss = discriminators.DiscriminatorLoss.monte_carlo(
            d_model,
            real_samples,
            fake_samples
        )
    d_loss.backward()
    optimizer_d.step()
    optimizer_d.zero_grad()

    g_loss = None
    if optimizer_g is not None:
        optimizer_g.zero_grad()
        discriminator_parameters = list(d_model.parameters())
        original_requires_grad = [
            parameter.requires_grad for parameter in discriminator_parameters
        ]
        for parameter in discriminator_parameters:
            parameter.requires_grad_(False)
        if loss_mode == "riemann_sum":
            g_loss = generators.GeneratorLoss.riemann_sum(
                g_model,
                d_model,
                z_samples,
                p_z_train,
                delta_z
            )
        else:
            g_loss = generators.GeneratorLoss.monte_carlo(
                g_model,
                d_model,
                NUM_SAMPLES
            )
        g_loss.backward()
        for parameter, requires_grad in zip(
            discriminator_parameters, original_requires_grad
        ):
            parameter.requires_grad_(requires_grad)
        optimizer_g.step()

    return d_loss.detach(), None if g_loss is None else g_loss.detach()


def run_experiment(exp_num, update_method):
    starter_experiment = (
        discriminators.SingleNeuronD,
        generators.StaticSinglePeakG,
        False,
        LEARNING_RATE
    )
    experiment_models = {
        1: starter_experiment,
        # TODO: Replace this fallback with Experiment 2's model configuration.
        2: (
        discriminators.DoubleNeuronD,
        generators.StaticSinglePeakG,
        False,
        LEARNING_RATE),
        # TODO: Replace this fallback with Experiment 3's model configuration.
        3: (
        discriminators.TripleNeuronD,
        generators.StaticSinglePeakG,
        False,
        LEARNING_RATE),
        # TODO: Replace this fallback with Experiment 4's model configuration.
        4: (
        discriminators.TripleNeuronD,
        generators.DoubleNeuronG,
        True,
        LEARNING_RATE),
        # TODO: Replace this fallback with Experiment 5's model configuration.
        5: (
        discriminators.TripleNeuronD,
        generators.TripleNeuronG,
        True,
        LEARNING_RATE),
        # TODO: Replace this fallback with Experiment 6's model configuration.
        6: (
        discriminators.TripleNeuronD,
        generators.TripleNeuronG,
        True,
        LEARNING_RATE),
    }
    data_dist = data.RealDataDistribution()
    x_smooth = torch.linspace(data_dist.x_min, data_dist.x_max, 500)
    p_data_smooth = data_dist.get_p_data_1d(x_smooth)
    d_class, g_class, train_generator, learning_rate_d = experiment_models[exp_num]

    for loss_mode in ("riemann_sum", "monte_carlo"):
        print(f"Running Experiment {exp_num} with {loss_mode} using {update_method} updates")
        delta_x = (data_dist.x_max - data_dist.x_min) / NUM_SAMPLES
        x_samples = torch.linspace(
            data_dist.x_min,
            data_dist.x_max - delta_x,
            NUM_SAMPLES
        )
        p_data_train = data_dist.get_p_data_1d(x_samples)

        # Initialize z_samples and p_z_train for generator loss, may be replaced at different 
        # experiment branches
        z_samples = x_samples
        p_z_train = data.get_pdf_1d(z_samples, 0.0, 1.0)

        d_model = d_class()
        g_model = g_class()
        optimizer_d = (
            optim.Adam(d_model.parameters(), lr=learning_rate_d)
            if update_method == "torch" else None
        )
        optimizer_g = (
            optim.Adam(g_model.parameters(), lr=LEARNING_RATE)
            if train_generator and update_method == "torch" else None
        )

        for _ in range(1000):
            if loss_mode == "riemann_sum":
                real_samples = x_samples
                if train_generator:
                    with torch.no_grad():
                        fake_samples = g_model(z_samples)
                    p_fake_train = p_z_train
                else:
                    fake_samples = x_samples
                    p_fake_train = g_model.get_pdf(x_samples)
                delta_fake = delta_x
            else:
                real_samples = data_dist.sample_real(NUM_SAMPLES)
                with torch.no_grad():
                    fake_samples = g_model.sample_fake(NUM_SAMPLES)
                z_samples = torch.randn(NUM_SAMPLES)

            if update_method == "custom":
                custom_gan_step(
                    d_model,
                    g_model,
                    loss_mode,
                    learning_rate_d,
                    LEARNING_RATE,
                    real_samples,
                    fake_samples,
                    p_data_train,
                    p_fake_train if loss_mode == "riemann_sum" else None,
                    delta_x if loss_mode == "riemann_sum" else None,
                    delta_fake if loss_mode == "riemann_sum" else None,
                    z_samples,
                    p_z_train,
                    delta_x
                )
            else:
                torch_gan_step(
                    d_model,
                    g_model,
                    optimizer_d,
                    optimizer_g,
                    loss_mode,
                    real_samples,
                    fake_samples,
                    p_data_train,
                    p_fake_train if loss_mode == "riemann_sum" else None,
                    delta_x if loss_mode == "riemann_sum" else None,
                    delta_fake if loss_mode == "riemann_sum" else None,
                    z_samples,
                    p_z_train,
                    delta_x
                )

        result_filename = f"exp{exp_num}_{loss_mode}_{update_method}_result.png"
        title = f"Exp {exp_num} 1D GAN ({loss_mode}, {update_method})"
        if train_generator:
            visualizer.plot_gan_curves_approx(
                x_smooth, p_data_smooth, g_model, d_model, title, result_filename
            )
        else:
            visualizer.plot_gan_curves(
                x_smooth,
                p_data_smooth,
                g_model.get_pdf(x_smooth),
                d_model,
                title,
                result_filename
            )


if __name__ == "__main__":
    for experiment in range(1, 5):
        run_experiment(experiment, "torch")
    torch.manual_seed(42)
    run_experiment(5, "torch")
    torch.manual_seed(42)
    run_experiment(6, "custom")

    # TODO: Report: Plot loss-vs-iteration, loss-vs-each-neuron-parameter, and
    # derivative-vs-each-neuron-parameter; analyze how each parameter affects loss.
    # TODO: Report: Show and analyze the default-parameter results for all experiments,
    # including generator and discriminator behavior.
    # TODO: Report: Repeat the experiments and analyze the variation between runs.
    # TODO: Report: Show model plots, losses, and derivatives during training; analyze
    # the generator/discriminator performance trends as losses decrease.
    # TODO: Report: Vary the number of samples, learning rate and update iterations, then analyze the resulting trends.
