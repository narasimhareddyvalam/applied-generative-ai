import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# 1. DATA PREPARATION
# -------------------------------------------------------------------
# Load MNIST digits
(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()

# Normalize the data to [0.0, 1.0] and add the channel dimension.
# Hint: Convert or divide by 255.0 and use np.expand_dims.

# Step 1: here i am making the pictures ready.
# every pixel is a number from 0 to 255, so i divide by 255.
# now every pixel is a small number between 0 and 1.
# the drawn pictures at the end are also between 0 and 1,
# so now the real and the drawn pictures are easy to compare.
# i also tell the model that every picture has only one gray color.
x_train = np.expand_dims(x_train.astype("float32") / 255.0, -1)
x_test = np.expand_dims(x_test.astype("float32") / 255.0, -1)

# -------------------------------------------------------------------
# 2. THE SAMPLING LAYER (The Reparameterization Trick)
# -------------------------------------------------------------------
class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        
        # Generate a random normal tensor (epsilon) matching the shape.
        # Hint: Use tf.random.normal with shape=(batch, dim).

        # Step 2: here i am doing the random pick part.
        # the encoder do not give one exact spot for a picture.
        # it give a middle spot, and how far it can move from there.
        # here i pick a random spot close to that middle spot.
        # i keep the random part separate,
        # so the model can still learn from its mistakes.
        epsilon = tf.random.normal(shape=(batch, dim))

        # Return the sampled z value using the VAE formula.
        # Formula: mean + exp(0.5 * log_var) * epsilon
        # this line move the random spot to the right place,
        # using the middle spot and how far it can move.
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# -------------------------------------------------------------------
# 3. BUILD THE ENCODER AND DECODER
# -------------------------------------------------------------------
# with only 2 numbers my 4 always come out like a 9, even after more training.
# 4 and 9 look almost the same, so with 2 numbers they land on almost the same spot.
# with 8 numbers the model have more room to keep 4 and 9 apart.
latent_dim = 8  # Squeezing the image down to just 8 numbers

# --- ENCODER ---
encoder_inputs = layers.Input(shape=(28, 28, 1))

# Flatten inputs, add a Dense layer (128 units, relu), 
# then create z_mean and z_log_var layers (latent_dim units each).

# Step 3: here i am building the encoder, the part that make the picture small.
# first it change the 28 x 28 picture into one long line of 784 numbers.
# then it learn the shapes of the digits.
# at the end it give the middle spot and how far it can move,
# using only 8 numbers for each picture.
x = layers.Flatten()(encoder_inputs)
x = layers.Dense(128, activation="relu")(x)
z_mean = layers.Dense(latent_dim)(x)
z_log_var = layers.Dense(latent_dim)(x)

# Use the Sampling custom layer
z = Sampling()([z_mean, z_log_var])
encoder = models.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

# --- DECODER ---
latent_inputs = layers.Input(shape=(latent_dim,))

# Pass latent_inputs through a Dense layer (128 units, relu),
# then pass through a Dense layer to reconstruct pixels (28 * 28 units, sigmoid),
# and finally reshape the output back into a 3D matrix shape (28, 28, 1).

# Step 3 again: here i am building the decoder, it is the encoder in reverse.
# it take the 8 numbers and make them big again, 784 numbers, one for every pixel.
# every pixel is between 0 and 1, same like the pictures from step 1.
# last i put the 784 numbers back into a 28 x 28 picture.
x = layers.Dense(128, activation="relu")(latent_inputs)
decoder_outputs = layers.Dense(28 * 28, activation="sigmoid")(x)
decoder_outputs = layers.Reshape((28, 28, 1))(decoder_outputs)

decoder = models.Model(latent_inputs, decoder_outputs, name="decoder")

# -------------------------------------------------------------------
# 4. BUILD THE COMPLETE VAE MODEL WITH CUSTOM LOSS
# -------------------------------------------------------------------
class VAE(models.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            
            # Calculate the Reconstruction Loss using binary crossentropy
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(tf.keras.losses.binary_crossentropy(data, reconstruction), axis=(1, 2))
            )
            
            # EXERCISE: Implement the KL Divergence Loss mathematical formula.
            # Formula: -0.5 * (1 + log_var - square(mean) - exp(log_var))

            # Step 4: here i am writing the second loss.
            # the first loss above check if the drawn picture look like the real one.
            # this second loss keep all the digits close together, with no empty gaps.
            # because of this, later i can pick any spot in the middle
            # and still get a real looking digit.
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            
            total_loss = reconstruction_loss + kl_loss
            
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        return {"loss": total_loss, "recon_loss": reconstruction_loss, "kl_loss": kl_loss}

# Instantiate and compile the VAE
vae = VAE(encoder, decoder)
vae.compile(optimizer='adam')

# Train for 30 epochs
# with 10 rounds of training my digits was very blurry,
# and the 4 and 7 come out like 9.
# one round means the model look at all 60,000 pictures one time,
# so with 30 rounds the model get 3 times more practice.
vae.fit(x_train, epochs=30, batch_size=128)

# -------------------------------------------------------------------
# 5. VISUALIZING MULTIPLE RECONSTRUCTION PAIRS
# -------------------------------------------------------------------
# Set the number of test images you want to compare side-by-side.
num_images = 6
original_images = x_test[:num_images]

# Use your trained encoder to predict the latent variables (z) for the original test images.
# Hint: encoder.predict() returns three elements: mean, log_var, and z. We want z.

# Step 5: here i am testing the model on 6 pictures it never seen before.
# the encoder make each picture small, only 8 numbers.
# i only need these 8 numbers, so i skip the other two things with _.
_, _, z_sampled = encoder.predict(original_images)

# Use your trained decoder to generate reconstructed images from z_sampled.
# then the decoder take those 8 numbers and draw the digit again.
reconstructed_images = decoder.predict(z_sampled)

# Set up a grid: 2 rows (Originals on top, Synthesized on bottom)
fig, axes = plt.subplots(nrows=2, ncols=num_images, figsize=(12, 5))

for i in range(num_images):
    # Top Row: Original Images
    axes[0, i].imshow(original_images[i].reshape(28, 28), cmap="gray")
    axes[0, i].axis("off")
    if i == 0:
        axes[0, i].set_title("Originals", loc="left", fontweight="bold", fontsize=12)
        
    # Bottom Row: VAE Synthesized Pairs
    axes[1, i].imshow(reconstructed_images[i].reshape(28, 28), cmap="gray")
    axes[1, i].axis("off")
    if i == 0:
        axes[1, i].set_title("Synthesized", loc="left", fontweight="bold", fontsize=12)

plt.tight_layout()
plt.show()
