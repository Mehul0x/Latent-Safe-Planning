# Multiprocessing and DINOv3 imports
import sys
import os
import multiprocessing as mp
mp.set_start_method('spawn', force=True)
import csv
import torch
from transformers import AutoImageProcessor, AutoModel
# Go up one directory from the current script's location (from World-Model to car-racing)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Add the project root to the Python path
sys.path.insert(0, project_root)

import argparse
from env.car_racing_mod import CarRacing
from collections import deque
from env.CarRacingDQNAgent import CarRacingDQNAgent
from env.common_functions import process_state_image
from env.common_functions import generate_state_frame_stack_from_queue

RENDER                        = False
STARTING_EPISODE              = 1
ENDING_EPISODE                = 500
SKIP_FRAMES                   = 0
TRAINING_BATCH_SIZE           = 64
SAVE_TRAINING_FREQUENCY       = 25
UPDATE_TARGET_MODEL_FREQUENCY = 5


# CSV worker: only saves CSV rows
def csv_worker(csv_queue, stop_event):
    while not stop_event.is_set() or not csv_queue.empty():
        try:
            csv_path, rows = csv_queue.get_nowait()
            with open(csv_path, 'a', newline='') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerows(rows)
            csv_queue.task_done()
        except Exception:
            pass
        if csv_queue.empty():
            mp.Event().wait(0.001)


# Encoder worker: only computes DINOv3 embeddings, returns them via result_queue
def encoder_worker(encode_queue, result_queue, stop_event, encoder, processor, device):
    import traceback
    import queue as py_queue
    while not stop_event.is_set() or not encode_queue.empty():
        try:
            image_name, stack = encode_queue.get_nowait()
            inputs = processor(stack, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                # embedding = encoder(**inputs).last_hidden_state.mean(dim=1).cpu().numpy()
                embedding = encoder(**inputs).last_hidden_state[:, 1:, :].squeeze(0).cpu().numpy()

            # print(embedding.shape)
            # Put result in result_queue (image_name, embedding)
            result_queue.put((image_name, embedding))
            encode_queue.task_done()
        except py_queue.Empty:
            pass
        except Exception:
            print("error in encoding worker:")
            traceback.print_exc()
        if encode_queue.empty():
            mp.Event().wait(0.001)

# Embedding saver worker: saves embeddings from result_queue to disk
def embedding_saver_worker(result_queue, stop_event, encoding_dir):
    import numpy as np
    import queue as py_queue
    while not stop_event.is_set() or not result_queue.empty():
        try:
            image_name, embedding = result_queue.get_nowait()
            os.makedirs(encoding_dir, exist_ok=True)
            npy_path = os.path.join(encoding_dir, image_name.replace('.png', '.npy'))
            np.save(npy_path, embedding)
            result_queue.task_done()
        except py_queue.Empty:
            pass
        except Exception:
            print("error in embedding saver worker:")
            import traceback
            traceback.print_exc()
        if result_queue.empty():
            mp.Event().wait(0.001)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Training a DQN agent to play CarRacing.')
    parser.add_argument('-m', '--model', help='Specify the last trained model path if you want to continue training after it.')
    parser.add_argument('-s', '--start', type=int, help='The starting episode, default to 1.')
    parser.add_argument('-e', '--end', type=int, help='The ending episode, default to 1000.')
    parser.add_argument('-p', '--epsilon', type=float, default=1.0, help='The starting epsilon of the agent, default to 1.0.')
    args = parser.parse_args()

    env = CarRacing(render_mode='rgb_array')
    agent = CarRacingDQNAgent(epsilon=args.epsilon)
    if args.model:
        agent.load(args.model)
    if args.start:
        STARTING_EPISODE = args.start
    if args.end:
        ENDING_EPISODE = args.end

    # DINOv3 setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = AutoImageProcessor.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m")
    encoder = AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m").to(device)
    encoding_dir = os.path.join(project_root, 'World-Model/encodings')

    # Worker setup
    csv_path = os.path.join(project_root, 'World-Model/action_data.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(['Episode', 'Step', 'Image_Name', 'Action_Steer', 'Action_Gas', 'Action_Brake', 'Safety'])


    manager = mp.Manager()
    csv_queue = manager.Queue()
    encode_queue = manager.Queue()
    result_queue = manager.Queue()
    stop_event = manager.Event()

    csv_proc = mp.Process(target=csv_worker, args=(csv_queue, stop_event))
    encoder_proc = mp.Process(target=encoder_worker, args=(encode_queue, result_queue, stop_event, encoder, processor, device))
    embedding_saver_proc = mp.Process(target=embedding_saver_worker, args=(result_queue, stop_event, encoding_dir))
    csv_proc.start()
    encoder_proc.start()
    embedding_saver_proc.start()

    for e in range(STARTING_EPISODE, ENDING_EPISODE+1):
        init_state, _ = env.reset()
        init_state = process_state_image(init_state)

        total_reward = 0
        negative_reward_counter = 0
        state_frame_stack_queue = deque([init_state]*agent.frame_stack_num, maxlen=agent.frame_stack_num)
        time_frame_counter = 1
        done = False
        truncated = False

        while True:
            if RENDER:
                env.render()

            current_state_frame_stack = generate_state_frame_stack_from_queue(state_frame_stack_queue)
            action = agent.act(current_state_frame_stack)

            reward = 0
            for _ in range(SKIP_FRAMES+1):
                next_state, r, terminated, truncated, info, safety = env.step(action)
                reward += r
                done = terminated or truncated
                if done:
                    break

            negative_reward_counter = negative_reward_counter + 1 if time_frame_counter > 100 and reward < 0 else 0
            if action[1] == 1 and action[2] == 0:
                reward *= 1.5
            total_reward += reward

            next_state = process_state_image(next_state)
            state_frame_stack_queue.append(next_state)
            next_state_frame_stack = generate_state_frame_stack_from_queue(state_frame_stack_queue)

            agent.memorize(current_state_frame_stack, action, reward, next_state_frame_stack, done)

            # Save encoded stack and action after every step
            image_name = f'episode_{e}_step_{time_frame_counter}.png'
            csv_row = [(e, time_frame_counter, image_name, action[0], action[1], action[2], safety)]
            csv_queue.put((csv_path, csv_row))
            encode_queue.put((image_name, current_state_frame_stack))
            # Optionally, you can retrieve embeddings from result_queue here if needed

            if done or negative_reward_counter >= 25 or total_reward < 0:
                print('Episode: {}/{}, Scores(Time Frames): {}, Total Rewards(adjusted): {:.2}, Epsilon: {:.2}'.format(e, ENDING_EPISODE, time_frame_counter, float(total_reward), float(agent.epsilon)))
                break
            if len(agent.memory) > TRAINING_BATCH_SIZE:
                agent.replay(TRAINING_BATCH_SIZE)
            time_frame_counter += 1

        if e % UPDATE_TARGET_MODEL_FREQUENCY == 0:
            agent.update_target_model()
        if e % SAVE_TRAINING_FREQUENCY == 0:
            agent.save('car-racing/save/trial_{}.h5'.format(e))

    env.close()
    stop_event.set()
    csv_proc.join()
    encoder_proc.join()
    embedding_saver_proc.join()
