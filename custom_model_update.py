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
        with torch.no_grad():

            # We calculate D(x) `real_u0` and D(G(z)) `fake_u0` for the real and fake samples
            real_yh1 = torch.sigmoid(d_model.w_1h * real_samples + d_model.b_1h)
            real_yh2 = torch.sigmoid(d_model.w_2h * real_samples + d_model.b_2h)
            real_u0 = torch.sigmoid(
                d_model.w_1o * real_yh1 + d_model.w_2o * real_yh2 + d_model.b_o
            )
            fake_yh1 = torch.sigmoid(d_model.w_1h * fake_samples + d_model.b_1h)
            fake_yh2 = torch.sigmoid(d_model.w_2h * fake_samples + d_model.b_2h)
            fake_u0 = torch.sigmoid(
                d_model.w_1o * fake_yh1 + d_model.w_2o * fake_yh2 + d_model.b_o
            )

            # Start here

            # AI: We calculate the gradients for the discriminator's weights and biases based on the Riemann sum estimates
            # aka \frac{deltaL_real}{du^0_real}
            grad_real = (
                -real_u0 * (1.0 - real_u0) / (real_u0 + _EPSILON)
                * p_data_train * delta_real
            )
            # aka \frac{deltaL_fake}{du^0_fake}
            grad_fake = (
                fake_u0 * (1.0 - fake_u0) / (1.0 - fake_u0 + _EPSILON)
                * p_fake_train * delta_fake
            )

            # AI: Update the discriminator's weights and biases 
            # We want \frac{dL}{dw^o_1}, \frac{dL}{dw^o_2}, \frac{dL}{db^0}
            # \frac{dL}{dw^o_1}
            # = \frac{dL_real}{dw^o_1} + \frac{dL_fake}{dw^o_1} 
            # = \frac{dL_real}{du^o_real} * \frac{du^o_real}{dw^o_1} + \frac{dL_fake}{du^o_fake} * \frac{du^o_fake}{dw^o_1}
            # and we know the result of \frac{du^o_real}{dw^o_1} is y^h_1 of the real data and the result of \frac{du^o_real}{dw^o_1} is y^h_1 of the fake data    
            grad_w_1o = torch.sum(grad_real * real_yh1) + torch.sum(grad_fake * fake_yh1)
            # Same as above
            grad_w_2o = torch.sum(grad_real * real_yh2) + torch.sum(grad_fake * fake_yh2)
            # Same as above
            grad_b_o = torch.sum(grad_real) + torch.sum(grad_fake)

            # This is \frac{dL}{dw^h_1}
            # = sum(\frac{dLreal}{dureal^0} * \frac{dureal^0}{dyreal^h_1} * \frac{dyreal^h_1}{dureal^h_1} * \frac{dureal^h_1}{dw^h_1})
            # + sum(\frac{dLfake}{dufake^0} * \frac{dufake^0}{dyfake^h_1} * \frac{dyfake^h_1}{dufake^h_1} * \frac{dufake^h_1}{dw^h_1})
            # real_yh1 * (1.0 - real_yh1) is the derivatives of the sigmoid function aka \frac{dyreal^h_1}{dureal^h_1}
            # Same calculation process for fake data
            grad_w_1h = (
                torch.sum(
                    grad_real * d_model.w_1o * real_yh1 * (1.0 - real_yh1) * real_samples
                )
                + torch.sum(
                    grad_fake * d_model.w_1o * fake_yh1 * (1.0 - fake_yh1) * fake_samples
                )
            )
            # Same as above
            grad_b_1h = (
                torch.sum(grad_real * d_model.w_1o * real_yh1 * (1.0 - real_yh1))
                + torch.sum(grad_fake * d_model.w_1o * fake_yh1 * (1.0 - fake_yh1))
            )
            # Same as above
            grad_w_2h = (
                torch.sum(
                    grad_real * d_model.w_2o * real_yh2 * (1.0 - real_yh2) * real_samples
                )
                + torch.sum(
                    grad_fake * d_model.w_2o * fake_yh2 * (1.0 - fake_yh2) * fake_samples
                )
            )
            # Same as above
            grad_b_2h = (
                torch.sum(grad_real * d_model.w_2o * real_yh2 * (1.0 - real_yh2))
                + torch.sum(grad_fake * d_model.w_2o * fake_yh2 * (1.0 - fake_yh2))
            )

            # AI: Update the discriminator's weights and biases using the calculated gradients and learning rate
            d_model.w_1h.sub_(learning_rate_d * grad_w_1h)
            d_model.b_1h.sub_(learning_rate_d * grad_b_1h)
            d_model.w_2h.sub_(learning_rate_d * grad_w_2h)
            d_model.b_2h.sub_(learning_rate_d * grad_b_2h)
            d_model.w_1o.sub_(learning_rate_d * grad_w_1o)
            d_model.w_2o.sub_(learning_rate_d * grad_w_2o)
            d_model.b_o.sub_(learning_rate_d * grad_b_o)

        # TODO: Report: derive Riemann estimates for G's weight/bias parameters
        # (W1, b1, W2, b2), propagating the generator loss through D and
        # weighting latent samples by p_z_train * delta_z.
        # TODO: Implement those Riemann generator gradients and update G.
        with torch.no_grad():
            # AI: We calculate the forward pass for the generator's output through the discriminator
            generated = g_model(z_samples)
            d_h1 = torch.sigmoid(d_model.w_1h * generated + d_model.b_1h)
            d_h2 = torch.sigmoid(d_model.w_2h * generated + d_model.b_2h)
            d_output = torch.sigmoid(
                d_model.w_1o * d_h1 + d_model.w_2o * d_h2 + d_model.b_o
            )
            # AI: We calculate the gradients for the discriminator's output with respect to the generated samples
            grad_d_output = (
                -d_output * (1.0 - d_output) / (d_output + _EPSILON)
                * p_z_train * delta_z
            )
            grad_generated = grad_d_output * (
                d_model.w_1o * d_h1 * (1.0 - d_h1) * d_model.w_1h
                + d_model.w_2o * d_h2 * (1.0 - d_h2) * d_model.w_2h
            )

            # AI: We calculate the gradients for the generator's weights and biases based on the Riemann sum estimates
            g_h1 = torch.sigmoid(g_model.w_1h * z_samples + g_model.b_1h)
            g_h2 = torch.sigmoid(g_model.w_2h * z_samples + g_model.b_2h)
            grad_w_1o = torch.sum(grad_generated * g_h1)
            grad_w_2o = torch.sum(grad_generated * g_h2)
            grad_b_o = torch.sum(grad_generated)
            grad_w_1h = torch.sum(
                grad_generated * g_model.w_1o * g_h1 * (1.0 - g_h1) * z_samples
            )
            grad_b_1h = torch.sum(
                grad_generated * g_model.w_1o * g_h1 * (1.0 - g_h1)
            )
            grad_w_2h = torch.sum(
                grad_generated * g_model.w_2o * g_h2 * (1.0 - g_h2) * z_samples
            )
            grad_b_2h = torch.sum(
                grad_generated * g_model.w_2o * g_h2 * (1.0 - g_h2)
            )

            # AI: Update the generator's weights and biases using the calculated gradients and learning rate
            g_model.w_1h.sub_(learning_rate_g * grad_w_1h)
            g_model.b_1h.sub_(learning_rate_g * grad_b_1h)
            g_model.w_2h.sub_(learning_rate_g * grad_w_2h)
            g_model.b_2h.sub_(learning_rate_g * grad_b_2h)
            g_model.w_1o.sub_(learning_rate_g * grad_w_1o)
            g_model.w_2o.sub_(learning_rate_g * grad_w_2o)
            g_model.b_o.sub_(learning_rate_g * grad_b_o)
        pass
    elif loss_mode == "monte_carlo":
        # TODO: Report: derive Monte Carlo estimates for D's weight/bias parameters
        # (W1, b1, W2, b2), averaging the real and fake gradients over samples.
        # TODO: Implement those Monte Carlo discriminator gradients and update D.
        with torch.no_grad():
            real_h1 = torch.sigmoid(d_model.w_1h * real_samples + d_model.b_1h)
            real_h2 = torch.sigmoid(d_model.w_2h * real_samples + d_model.b_2h)
            real_output = torch.sigmoid(
                d_model.w_1o * real_h1 + d_model.w_2o * real_h2 + d_model.b_o
            )
            fake_h1 = torch.sigmoid(d_model.w_1h * fake_samples + d_model.b_1h)
            fake_h2 = torch.sigmoid(d_model.w_2h * fake_samples + d_model.b_2h)
            fake_output = torch.sigmoid(
                d_model.w_1o * fake_h1 + d_model.w_2o * fake_h2 + d_model.b_o
            )

            grad_real = (
                -real_output * (1.0 - real_output) / (real_output + _EPSILON)
            )
            grad_fake = (
                fake_output * (1.0 - fake_output) / (1.0 - fake_output + _EPSILON)
            )

            grad_w_1o = torch.mean(grad_real * real_h1) + torch.mean(grad_fake * fake_h1)
            grad_w_2o = torch.mean(grad_real * real_h2) + torch.mean(grad_fake * fake_h2)
            grad_b_o = torch.mean(grad_real) + torch.mean(grad_fake)
            grad_w_1h = (
                torch.mean(
                    grad_real * d_model.w_1o * real_h1 * (1.0 - real_h1) * real_samples
                )
                + torch.mean(
                    grad_fake * d_model.w_1o * fake_h1 * (1.0 - fake_h1) * fake_samples
                )
            )
            grad_b_1h = (
                torch.mean(grad_real * d_model.w_1o * real_h1 * (1.0 - real_h1))
                + torch.mean(grad_fake * d_model.w_1o * fake_h1 * (1.0 - fake_h1))
            )
            grad_w_2h = (
                torch.mean(
                    grad_real * d_model.w_2o * real_h2 * (1.0 - real_h2) * real_samples
                )
                + torch.mean(
                    grad_fake * d_model.w_2o * fake_h2 * (1.0 - fake_h2) * fake_samples
                )
            )
            grad_b_2h = (
                torch.mean(grad_real * d_model.w_2o * real_h2 * (1.0 - real_h2))
                + torch.mean(grad_fake * d_model.w_2o * fake_h2 * (1.0 - fake_h2))
            )

            d_model.w_1h.sub_(learning_rate_d * grad_w_1h)
            d_model.b_1h.sub_(learning_rate_d * grad_b_1h)
            d_model.w_2h.sub_(learning_rate_d * grad_w_2h)
            d_model.b_2h.sub_(learning_rate_d * grad_b_2h)
            d_model.w_1o.sub_(learning_rate_d * grad_w_1o)
            d_model.w_2o.sub_(learning_rate_d * grad_w_2o)
            d_model.b_o.sub_(learning_rate_d * grad_b_o)

        # TODO: Report: derive Monte Carlo estimates for G's weight/bias parameters
        # (W1, b1, W2, b2), propagating the averaged generator loss gradient
        # through D using the sampled latent values z_samples.
        # TODO: Implement those Monte Carlo generator gradients and update G.
        with torch.no_grad():
            generated = g_model(z_samples)
            d_h1 = torch.sigmoid(d_model.w_1h * generated + d_model.b_1h)
            d_h2 = torch.sigmoid(d_model.w_2h * generated + d_model.b_2h)
            d_output = torch.sigmoid(
                d_model.w_1o * d_h1 + d_model.w_2o * d_h2 + d_model.b_o
            )
            grad_d_output = (
                -d_output * (1.0 - d_output) / (d_output + _EPSILON)
            )
            grad_generated = grad_d_output * (
                d_model.w_1o * d_h1 * (1.0 - d_h1) * d_model.w_1h
                + d_model.w_2o * d_h2 * (1.0 - d_h2) * d_model.w_2h
            )

            g_h1 = torch.sigmoid(g_model.w_1h * z_samples + g_model.b_1h)
            g_h2 = torch.sigmoid(g_model.w_2h * z_samples + g_model.b_2h)
            grad_w_1o = torch.mean(grad_generated * g_h1)
            grad_w_2o = torch.mean(grad_generated * g_h2)
            grad_b_o = torch.mean(grad_generated)
            grad_w_1h = torch.mean(
                grad_generated * g_model.w_1o * g_h1 * (1.0 - g_h1) * z_samples
            )
            grad_b_1h = torch.mean(
                grad_generated * g_model.w_1o * g_h1 * (1.0 - g_h1)
            )
            grad_w_2h = torch.mean(
                grad_generated * g_model.w_2o * g_h2 * (1.0 - g_h2) * z_samples
            )
            grad_b_2h = torch.mean(
                grad_generated * g_model.w_2o * g_h2 * (1.0 - g_h2)
            )

            g_model.w_1h.sub_(learning_rate_g * grad_w_1h)
            g_model.b_1h.sub_(learning_rate_g * grad_b_1h)
            g_model.w_2h.sub_(learning_rate_g * grad_w_2h)
            g_model.b_2h.sub_(learning_rate_g * grad_b_2h)
            g_model.w_1o.sub_(learning_rate_g * grad_w_1o)
            g_model.w_2o.sub_(learning_rate_g * grad_w_2o)
            g_model.b_o.sub_(learning_rate_g * grad_b_o)
        pass
