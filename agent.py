from __future__ import print_function, division
import os
import random
import numpy as np
from base import BaseModel
from replay_memory import ReplayMemory
from utils import save_pkl, load_pkl
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers

class DQN(tf.keras.Model):
    def __init__(self, n_input, n_output):
        super(DQN, self).__init__()
        self.dense1 = tf.keras.layers.Dense(500, activation='relu')
        self.dense2 = tf.keras.layers.Dense(250, activation='relu')
        self.dense3 = tf.keras.layers.Dense(120, activation='relu')
        self.out = tf.keras.layers.Dense(n_output)

    def call(self, x):
        x = self.dense1(x)
        x = self.dense2(x)
        x = self.dense3(x)
        return self.out(x)
    
class Agent(BaseModel):
    def __init__(self, config, environment):

        self.weight_dir = 'weight'        
        self.env = environment
        #self.history = History(self.config)
        model_dir = './Model/a.model'
        self.memory = ReplayMemory(model_dir) 
        self.max_step = 100000 
        self.RB_number = 20
        self.num_vehicle = len(self.env.vehicles)
        self.action_all_with_power = np.zeros([self.num_vehicle, 3, 2],dtype = 'int32')   # this is actions that taken by V2V links with power
        self.action_all_with_power_training = np.zeros([20, 3, 2],dtype = 'int32')   # this is actions that taken by V2V links with power
        self.reward = []
        self.learning_rate = 0.01
        self.learning_rate_minimum = 0.0001
        self.learning_rate_decay = 0.96
        self.learning_rate_decay_step = 500000
        self.target_q_update_step = 100
        self.discount = 0.5
        self.double_q = True

        self.n_input = config.get("n_input", 82)
        self.n_output = config.get("n_output", 60)
        self.discount = config.get("discount", 0.99)
        self.learning_rate = config.get("learning_rate", 0.00025)
        self.double_q = config.get("double_q", True)
        self.target_q_update_step = config.get("target_q_update_step", 1000)
        self.step = 0

        self.total_loss = 0.0
        self.total_q = 0.0
        self.update_count = 0
        self.q_net = DQN(self.n_input, self.n_output)
        self.target_q_net = DQN(self.n_input, self.n_output)
        # Optimizer
        self.optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=self.learning_rate,
            momentum=0.95,
            epsilon=0.01
        )
        # Initialize weights with dummy forward pass
        dummy_input = tf.random.normal([1, self.n_input])
        self.q_net(dummy_input)
        self.target_q_net(dummy_input)
        # Sync weights
        self.update_target_q_network()
        
        self.V2V_number = 3 * len(self.env.vehicles)    # every vehicle need to communicate with 3 neighbors  
        self.training = True
        #self.actions_all = np.zeros([len(self.env.vehicles),3], dtype = 'int32')
    def merge_action(self, idx, action):
        self.action_all_with_power[idx[0], idx[1], 0] = action % self.RB_number
        self.action_all_with_power[idx[0], idx[1], 1] = int(np.floor(action/self.RB_number))
    def get_state(self, idx):
    # ===============
    #  Get State from the environment
    # =============
        V2V_channel = (self.env.V2V_channels_with_fastfading[idx[0],self.env.vehicles[idx[0]].destinations[idx[1]],:] - 80)/60
        V2I_channel = (self.env.V2I_channels_with_fastfading[idx[0], :] - 80)/60
        V2V_interference = (-self.env.V2V_Interference_all[idx[0],idx[1],:] - 60)/60
        NeiSelection = np.zeros(self.RB_number)
        for i in range(3):
            for j in range(3):
                if self.training:
                    NeiSelection[self.action_all_with_power_training[self.env.vehicles[idx[0]].neighbors[i], j, 0 ]] = 1
                else:
                    NeiSelection[self.action_all_with_power[self.env.vehicles[idx[0]].neighbors[i], j, 0 ]] = 1
                   
        for i in range(3):
            if i == idx[1]:
                continue
            if self.training:
                if self.action_all_with_power_training[idx[0],i,0] >= 0:
                    NeiSelection[self.action_all_with_power_training[idx[0],i,0]] = 1
            else:
                if self.action_all_with_power[idx[0],i,0] >= 0:
                    NeiSelection[self.action_all_with_power[idx[0],i,0]] = 1
        time_remaining = np.asarray([self.env.demand[idx[0],idx[1]] / self.env.demand_amount])
        load_remaining = np.asarray([self.env.individual_time_limit[idx[0],idx[1]] / self.env.V2V_limit])
        #print('shapes', time_remaining.shape,load_remaining.shape)
        return np.concatenate((V2I_channel, V2V_interference, V2V_channel, NeiSelection, time_remaining, load_remaining))#,time_remaining))
        #return np.concatenate((V2I_channel, V2V_interference, V2V_channel, time_remaining, load_remaining))#,time_remaining))
    def predict(self, s_t,  step, test_ep = False):
        # ==========================
        #  Select actions
        # ======================
        ep = 1/(step/1000000 + 1)
        if random.random() < ep and test_ep == False:   # epsion to balance the exporation and exploition
            action = np.random.randint(60)
        else:          
            #action =  self.q_action.eval({self.s_t:[s_t]})[0] 
            
            s_t = tf.convert_to_tensor([s_t], dtype=tf.float32)  # Add batch dimension
            q_values = self.q_net(s_t)  # shape: (1, num_actions)
            action = tf.argmax(q_values[0]).numpy()  # Get action index from Q-values
            
        return action
    def observe(self, prestate, state, reward, action):
        # -----------
        # Collect Data for Training 
        # ---------
        self.memory.add(prestate, state, reward, action) # add the state and the action and the reward to the memory
        #print(self.step)
        if self.step > 0:
            if self.step % 50 == 0:
                #print('Training')
                self.q_learning_mini_batch()            # training a mini batch
                #self.save_weight_to_pkl()
            if self.step % self.target_q_update_step == self.target_q_update_step - 1:
                #print("Update Target Q network:")
                self.update_target_q_network()           # ?? what is the meaning ??
    def train(self):        
        self.update_count= 0
        self.total_loss, self.total_q = 0.,0.

        self.env.new_random_game(20)
        for self.step in (range(0, 40000)): # need more configuration
            if self.step == 0:                   # initialize set some varibles
                self.update_count= 0, 
                self.total_loss, self.total_q = 0., 0.

                
            # prediction
            # action = self.predict(self.history.get())
            if (self.step % 2000 == 1):
                self.env.new_random_game(20)
            print("step:", self.step)
            state_old = self.get_state([0,0])
            #print("state", state_old)
            self.training = True
            for k in range(1):
                for i in range(len(self.env.vehicles)):              
                    for j in range(3): 
                        state_old = self.get_state([i,j]) 
                        action = self.predict(state_old, self.step)                    
                        #self.merge_action([i,j], action)   
                        self.action_all_with_power_training[i, j, 0] = action % self.RB_number
                        self.action_all_with_power_training[i, j, 1] = int(np.floor(action/self.RB_number))                                                    
                        reward_train = self.env.act_for_training(self.action_all_with_power_training, [i,j]) 
                        state_new = self.get_state([i,j]) 
                        self.observe(state_old, state_new, reward_train, action)
            if (self.step % 200 == 0) and (self.step > 0):
                # testing 
                self.training = False
                number_of_game = 2
                if (self.step % 10000 == 0) and (self.step > 0):
                    number_of_game = 50 
                if (self.step == 38000):
                    number_of_game = 100               
                V2I_Rate_list = np.zeros(number_of_game)
                Fail_percent_list = np.zeros(number_of_game)
                for game_idx in range(number_of_game):
                    self.env.new_random_game(self.num_vehicle)
                    test_sample = 200
                    Rate_list = []
                    print('test game idx:', game_idx)
                    for k in range(test_sample):
                        print('Sample : ', k)
                        action_temp = self.action_all_with_power.copy()
                        for i in range(len(self.env.vehicles)):
                            self.action_all_with_power[i,:,0] = -1
                            sorted_idx = np.argsort(self.env.individual_time_limit[i,:])          
                            for j in sorted_idx:                   
                                state_old = self.get_state([i,j])
                                action = self.predict(state_old, self.step, True)
                                self.merge_action([i,j], action)
                            if i % (len(self.env.vehicles)/10) == 1:
                                action_temp = self.action_all_with_power.copy()
                                reward, percent = self.env.act_asyn(action_temp) #self.action_all)            
                                Rate_list.append(np.sum(reward))
                                print('V: ' , i, '  failure probability is: ', percent)
                        #print("actions", self.action_all_with_power)
                    V2I_Rate_list[game_idx] = np.mean(np.asarray(Rate_list))
                    Fail_percent_list[game_idx] = percent
                    #print("action is", self.action_all_with_power)
                    #print('action is that', action_temp[0,:])
                self.save_weight_to_pkl()
                print ('The number of vehicle is ', len(self.env.vehicles))
                print ('Mean of the V2I rate is that ', np.mean(V2I_Rate_list))
                print('Mean of Fail percent is that ', np.mean(Fail_percent_list))                   
                #print('Test Reward is ', np.mean(test_result))

    def train_step(self, s_t, a_t, target_q_t):
        with tf.GradientTape() as tape:
            q_values = self.q_net(s_t)
            q_acted = tf.reduce_sum(tf.one_hot(a_t, self.n_output) * q_values, axis=1)
            loss = tf.reduce_mean(tf.square(target_q_t - q_acted))  # MSE loss

        grads = tape.gradient(loss, self.q_net.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.q_net.trainable_variables))
        return loss.numpy()
    
    def q_learning_mini_batch(self):
        s_t, s_t_plus_1, action, reward = self.memory.sample()

        s_t = tf.convert_to_tensor(s_t, dtype=tf.float32)
        s_t_plus_1 = tf.convert_to_tensor(s_t_plus_1, dtype=tf.float32)
        action = tf.convert_to_tensor(action, dtype=tf.int32)
        reward = tf.convert_to_tensor(reward, dtype=tf.float32)

        if self.double_q:
            q_next_online = self.q_net(s_t_plus_1)
            pred_action = tf.argmax(q_next_online, axis=1)
            q_next_target = self.target_q_net(s_t_plus_1)
            indices = tf.stack([tf.range(tf.shape(pred_action)[0]), pred_action], axis=1)
            q_t_plus_1_with_pred_action = tf.gather_nd(q_next_target, indices)
            target_q_t = reward + self.discount * q_t_plus_1_with_pred_action
        else:
            q_next_target = self.target_q_net(s_t_plus_1)
            max_q_t_plus_1 = tf.reduce_max(q_next_target, axis=1)
            target_q_t = reward + self.discount * max_q_t_plus_1

        loss = self.train_step(s_t, action, target_q_t)

        self.total_loss += loss
        self.total_q += tf.reduce_mean(self.q_net(s_t)).numpy()
       # self.update_count += 1

        print(f"Loss: {loss:.4f}")
            

    def update_target_q_network(self):
        self.target_q_net.set_weights(self.q_net.get_weights())
        
    def save_weight_to_pkl(self): 
        if not os.path.exists(self.weight_dir):
            os.makedirs(self.weight_dir)
            
        model_path = os.path.join(self.weight_dir, "q_net_model.keras")  # use .keras or .h5
        self.q_net.save(model_path)
        print(f"Model saved to {model_path}")

        
    def load_weight_from_pkl(self):
        for name in self.w.keys():
            weight_value = load_pkl(os.path.join(self.weight_dir, f"{name}.pkl"))
            self.w[name].assign(weight_value)
        self.update_target_q_network()

      
    def play(self, n_step = 100, n_episode = 100, test_ep = None, render = False):
        number_of_game = 100
        V2I_Rate_list = np.zeros(number_of_game)
        Fail_percent_list = np.zeros(number_of_game)
        self.load_weight_from_pkl()
        self.training = False


        for game_idx in range(number_of_game):
            self.env.new_random_game(self.num_vehicle)
            test_sample = 200
            Rate_list = []
            print('test game idx:', game_idx)
            print('The number of vehicle is ', len(self.env.vehicles))
            time_left_list = []

            for k in range(test_sample):
                action_temp = self.action_all_with_power.copy()
                for i in range(len(self.env.vehicles)):
                    self.action_all_with_power[i, :, 0] = -1
                    sorted_idx = np.argsort(self.env.individual_time_limit[i, :])
                    for j in sorted_idx:
                        state_old = self.get_state([i, j])
                        time_left_list.append(state_old[-1])
                        action = self.predict(state_old, 0, True)
                        '''
                        if state_old[-1] <=0:
                            continue
                        power_selection = int(np.floor(action/self.RB_number))
                        if power_selection == 0:
                            power_select_list_0.append(state_old[-1])

                        if power_selection == 1:
                            power_select_list_1.append(state_old[-1])
                        if power_selection == 2:
                            power_select_list_2.append(state_old[-1])
                        '''
                        self.merge_action([i, j], action)
                    if i % (len(self.env.vehicles) / 10) == 1:
                        action_temp = self.action_all_with_power.copy()
                        reward, percent = self.env.act_asyn(action_temp)  # self.action_all)
                        Rate_list.append(np.sum(reward))
                # print("actions", self.action_all_with_power)
            '''
            number_0, bin_edges = np.histogram(power_select_list_0, bins = 10)

            number_1, bin_edges = np.histogram(power_select_list_1, bins = 10)

            number_2, bin_edges = np.histogram(power_select_list_2, bins = 10)


            p_0 = number_0 / (number_0 + number_1 + number_2)
            p_1 = number_1 / (number_0 + number_1 + number_2)
            p_2 = number_2 / (number_0 + number_1 + number_2)

            plt.plot(bin_edges[:-1]*0.1 + 0.01, p_0, 'b*-', label='Power Level 23 dB')
            plt.plot(bin_edges[:-1]*0.1 + 0.01, p_1, 'rs-', label='Power Level 10 dB')
            plt.plot(bin_edges[:-1]*0.1 + 0.01, p_2, 'go-', label='Power Level 5 dB')
            plt.xlim([0,0.12])
            plt.xlabel("Time left for V2V transmission (s)")
            plt.ylabel("Probability of power selection")
            plt.legend()
            plt.grid()
            plt.show()
            '''
            V2I_Rate_list[game_idx] = np.mean(np.asarray(Rate_list))
            Fail_percent_list[game_idx] = percent

            print('Mean of the V2I rate is that ', np.mean(V2I_Rate_list[0:game_idx] ))
            print('Mean of Fail percent is that ',percent, np.mean(Fail_percent_list[0:game_idx]))
            # print('action is that', action_temp[0,:])

        print('The number of vehicle is ', len(self.env.vehicles))
        print('Mean of the V2I rate is that ', np.mean(V2I_Rate_list))
        print('Mean of Fail percent is that ', np.mean(Fail_percent_list))
        # print('Test Reward is ', np.mean(test_result))
	




