from __future__ import division, print_function
import random
import argparse
import tensorflow as tf
from agent import Agent
from Environment import *

# Disable eager execution only if your Agent/Env require TF1.x graph behavior
# tf.compat.v1.disable_eager_execution()

# Argument parsing (replacement for tf.app.flags)
parser = argparse.ArgumentParser()

# Model
parser.add_argument('--model', type=str, default='m1', help='Type of model')
parser.add_argument('--dueling', action='store_true', help='Use dueling deep Q-network')
parser.add_argument('--double_q', action='store_true', help='Use double Q-learning')

# Environment
parser.add_argument('--env_name', type=str, default='Breakout-v0', help='Gym environment')
parser.add_argument('--action_repeat', type=int, default=4, help='Number of action repeats')

# Etc
parser.add_argument('--use_gpu', action='store_true', help='Use GPU')
parser.add_argument('--gpu_fraction', type=str, default='1/1', help='GPU memory fraction')
parser.add_argument('--display', action='store_true', help='Display game screen')
parser.add_argument('--is_train', action='store_false', help='Train or test mode')
parser.add_argument('--random_seed', type=int, default=123, help='Random seed')

args = parser.parse_args()

# Set seeds
tf.random.set_seed(args.random_seed)
random.seed(args.random_seed)

# Validate GPU fraction input
if not args.gpu_fraction:
    raise ValueError("--gpu_fraction should be defined")

def calc_gpu_fraction(fraction_string):
    idx, num = map(float, fraction_string.split('/'))
    fraction = 1 / (num - idx + 1)
    print(" [*] GPU : %.4f" % fraction)
    return fraction

def main():
    # Setup environment
    up_lanes = [3.5/2, 3.5/2 + 3.5, 250+3.5/2, 250+3.5+3.5/2, 500+3.5/2, 500+3.5+3.5/2]
    down_lanes = [250-3.5-3.5/2, 250-3.5/2, 500-3.5-3.5/2, 500-3.5/2, 750-3.5-3.5/2, 750-3.5/2]
    left_lanes = [3.5/2, 3.5/2 + 3.5, 433+3.5/2, 433+3.5+3.5/2, 866+3.5/2, 866+3.5+3.5/2]
    right_lanes = [433-3.5-3.5/2, 433-3.5/2, 866-3.5-3.5/2, 866-3.5/2, 1299-3.5-3.5/2, 1299-3.5/2]
    width = 750
    height = 1299

    Env = Environ(down_lanes, up_lanes, left_lanes, right_lanes, width, height)
    Env.new_random_game()

    # Configure GPU memory growth
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus and args.use_gpu:
        try:
            fraction = calc_gpu_fraction(args.gpu_fraction)
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=gpus[0].memory_limit * fraction)]
            )
            tf.config.experimental.set_memory_growth(gpus[0], True)
        except Exception as e:
            print("Could not configure GPU memory:", e)

    # Initialize Agent
    config = {
        "model": args.model,
        "dueling": args.dueling,
        "double_q": args.double_q,
        "is_train": args.is_train,
        "action_repeat": args.action_repeat
    }

    agent = Agent(config, Env)

    agent.train()
   # if args.is_train:
       # agent.train()
    #else:
       # agent.play()

if __name__ == '__main__':
    main()
