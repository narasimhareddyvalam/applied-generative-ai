# Lab 8: Generative Models

Models that create new content instead of only labelling it: a variational autoencoder that learns
how handwritten digits look and draws them again, and a web app that uses a large language model
to plan trips.

**Report:** [report.pdf](report.pdf), my full write-up for this lab with the approach, results and output screenshots.

## Problem 1: Variational autoencoder on MNIST

[`problem1-vae-mnist/vae_mnist.py`](problem1-vae-mnist/vae_mnist.py)

A VAE built in TensorFlow/Keras from the course's five-step skeleton:

1. **Data:** the 60,000 MNIST training digits, scaled to 0-1 to match the decoder's sigmoid output.
2. **Sampling layer:** the reparameterization trick, `z = mean + std × epsilon`, keeps the random
   part outside the path the gradients follow, so the mean and variance can still be learned.
3. **Encoder and decoder:** 28×28 image → 784 values → a dense layer of 128 → the mean and variance
   of the latent space; the decoder mirrors this back to a 28×28 image.
4. **Loss:** reconstruction loss plus KL divergence, which pulls the latent space toward a standard
   normal distribution so it has no gaps.
5. **Results:** six test digits the model has never seen, the originals above and the VAE's
   versions below.

![Original test digits and the VAE's reconstructions](problem1-vae-mnist/reconstructions.png)

**What changed the result:** with the skeleton's settings (a 2-number latent space, 10 epochs),
the 7 and the 4 came back looking like 9s and the 2 like an 8. Training for 30 epochs only made
sharper 9s. Widening the latent space from 2 to 8 numbers fixed it, because there was finally room
to keep similar digits like 4 and 9 apart. The final run uses `latent_dim = 8` and 30 epochs.

## Problem 2: AI trip planner

**Wayfarer** is a Flask web app that plans trips with an LLM: hour-by-hour itineraries, real
weather forecasts, budgets, a rainy-day plan and saved trips for each user.

It has its own repository: **[narasimhareddyvalam/Wayfarer](https://github.com/narasimhareddyvalam/Wayfarer)**.

## Running Problem 1

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd problem1-vae-mnist && ../.venv/bin/python vae_mnist.py
```

MNIST downloads automatically on the first run. Training takes a few minutes on a CPU; Google
Colab works too.
