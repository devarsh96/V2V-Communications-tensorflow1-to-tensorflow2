import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers

class DQN(Model):
    def __init__(self, n_input=82, n_output=60):
        super(DQN, self).__init__()
        self.fc1 = layers.Dense(500, activation='relu')
        self.fc2 = layers.Dense(250, activation='relu')
        self.fc3 = layers.Dense(120, activation='relu')
        self.out = layers.Dense(n_output, activation=None)  # Linear output for Q-values

    def call(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return self.out(x)


class Agent:
    def __init__(self, config):
        self.n_input = 82
        self.n_output = 60
        self.learning_rate = config.get("learning_rate", 0.00025)
        self.gamma = config.get("gamma", 0.99)

        self.q_net = DQN(self.n_input, self.n_output)
        self.target_q_net = DQN(self.n_input, self.n_output)
        self.optimizer = tf.keras.optimizers.RMSprop(learning_rate=self.learning_rate, momentum=0.95, epsilon=0.01)

        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=self.learning_rate,
            decay_steps=learning_rate_decay_step,
            decay_rate=learning_rate_decay,
            staircase=True)

        # Make sure both networks start with the same weights
        self.update_target_q_network()

    def update_target_q_network(self):
        self.target_q_net.set_weights(self.q_net.get_weights())

    def train_step(self, s_t, a_t, target_q_t):
        with tf.GradientTape() as tape:
            q_values = self.q_net(s_t)
            q_acted = tf.reduce_sum(tf.one_hot(a_t, self.n_output) * q_values, axis=1)
            loss = tf.reduce_mean(tf.square(target_q_t - q_acted))  # MSE loss

        grads = tape.gradient(loss, self.q_net.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.q_net.trainable_variables))
        return loss.numpy()
