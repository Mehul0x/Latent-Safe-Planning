import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from typing import List
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import re
import matplotlib.pyplot as plt

#TODO- add scheduler

# --- Data Utilities ---
# --- Data Utilities (Corrected) ---
class ActionDataset(Dataset):
    """
    Dataset for action_data.csv that is episode-aware.
    Each row: [episode_id, step_id, img_path, action_0, action_1, action_2, safety]
    """
    def __init__(self, csv_path, context_len=1, horizon_len=1, encoding_dir='car-racing/World-Model/encodings'):
        # Load data and name columns for clarity
        self.data = pd.read_csv(csv_path, header=None)
        self.data.columns = ['episode', 'step', 'img_file', 'action_steer', 'action_gas', 'action_brake', 'safety']
        
        self.context_len = context_len
        self.horizon_len = horizon_len
        self.encoding_dir = encoding_dir
        
        # Group data by episode to handle boundaries correctly
        self.episode_groups = self.data.groupby('episode')
        self.samples = self._make_samples()

    def _make_samples(self):
        """
        Generates a list of valid global indices. An index is valid if its
        entire context and horizon fall within the same episode.
        """
        samples = []
        for episode_id, group in self.episode_groups:
            episode_len = len(group)
            
            # Check if the episode is long enough to create at least one sample
            if episode_len >= self.context_len + self.horizon_len + 1:
                # The valid range for the *current* timestep 't' within this episode
                # starts after the context and ends before the horizon.
                # 'group.index' gives the original DataFrame indices for this episode.
                start_idx_local = self.context_len
                end_idx_local = episode_len - self.horizon_len
                
                for i in range(start_idx_local, end_idx_local):
                    # Get the global index from the group's index
                    global_idx = group.index[i]
                    samples.append(global_idx)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # 'i' is now a guaranteed valid global index from our _make_samples method
        i = self.samples[idx]
        
        # Context
        z_context = []
        a_context = []
        for j in range(i - self.context_len, i):
            row = self.data.iloc[j]
            # Use the image file name from column 2 (img_file)
            z_path = os.path.join(self.encoding_dir, row['img_file'].replace('.png', '.npy'))
            z = np.load(z_path)
            # Actions are in columns 3, 4, 5
            a = np.array(row[['action_steer', 'action_gas', 'action_brake']], dtype=np.float32)
            z_context.append(z)
            a_context.append(a)

        # Current
        current_row = self.data.iloc[i]
        z_t_path = os.path.join(self.encoding_dir, current_row['img_file'].replace('.png', '.npy'))
        z_t = np.load(z_t_path)
        a_t = np.array(current_row[['action_steer', 'action_gas', 'action_brake']], dtype=np.float32)

        # Future (Horizon)
        z_next_seq = []
        a_seq = []
        for k in range(1, self.horizon_len + 1):
            fut_row = self.data.iloc[i + k]
            fut_z_path = os.path.join(self.encoding_dir, fut_row['img_file'].replace('.png', '.npy'))
            z_next_seq.append(np.load(fut_z_path))
            a_seq.append(np.array(fut_row[['action_steer', 'action_gas', 'action_brake']], dtype=np.float32))

        return {
            'z_context': torch.tensor(np.stack(z_context), dtype=torch.float32),
            'a_context': torch.tensor(np.stack(a_context), dtype=torch.float32),
            'z_t': torch.tensor(z_t, dtype=torch.float32),
            'a_t': torch.tensor(a_t, dtype=torch.float32),
            'z_next_seq': torch.tensor(np.stack(z_next_seq), dtype=torch.float32),
            'a_seq': torch.tensor(np.stack(a_seq), dtype=torch.float32),
        }
    
# --- Model ---
class ActionMLP(nn.Module):
    # ... unchanged ...
    def __init__(self, action_dim, embed_dim, hidden_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, embed_dim)
        )
    def forward(self, a):
        return self.net(a)
    
class TransitionViT(nn.Module):
    def __init__(self, embed_dim, num_patches, action_dim, context_len, nhead=16, num_layers=6, mlp_dim=2048):
        super().__init__()
        self.context_len = context_len
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.action_encoder = ActionMLP(action_dim, embed_dim)
        self.time_pos = nn.Parameter(torch.randn(context_len+1, 1, embed_dim))
        self.patch_pos = nn.Parameter(torch.randn(1, num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead, dim_feedforward=mlp_dim, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, z_context, a_context, z_t, a_t, a_seq, horizon):
        preds = []
        z_prev = z_t
        a_prev = a_t
        for h in range(horizon):
            # print(z_context.shape, a_context.shape, z_prev.shape, a_prev.shape  )
            z_pred = self._forward_step(z_context, a_context, z_prev, a_prev)
            preds.append(z_pred)
            z_prev = z_pred.detach()
            a_prev = a_seq[:, h, :]
        preds = torch.stack(preds, dim=1)
        return preds

    def _forward_step(self, z_context, a_context, z_t, a_t):
        B, H, N, E = z_context.shape
        a_context_enc = self.action_encoder(a_context.view(B*H, -1)).view(B, H, 1, E).expand(-1, -1, N, -1)
        z_context_ = z_context + a_context_enc
        a_t_enc = self.action_encoder(a_t).unsqueeze(1).expand(-1, N, -1)
        z_t_ = z_t + a_t_enc
        z_seq = torch.cat([z_context_, z_t_.unsqueeze(1)], dim=1)
        z_seq = z_seq + self.time_pos[:H+1] + self.patch_pos
        z_seq = z_seq.view(B, (H+1)*N, E)
        seq_len = (H+1)*N
        mask = torch.triu(torch.ones(seq_len, seq_len, device=z_seq.device), diagonal=1).bool()
        z_out = self.transformer(z_seq, mask=mask)
        z_pred = z_out[:, -N:, :]
        z_pred = self.out_proj(z_pred)
        return z_pred

# --- Training & Validation ---
def validate(model, val_loader, device, horizon):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in val_loader:
            z_context = batch['z_context'].to(device)
            a_context = batch['a_context'].to(device)
            z_t = batch['z_t'].to(device)
            a_t = batch['a_t'].to(device)
            z_next_seq = batch['z_next_seq'].to(device)
            a_seq = batch['a_seq'].to(device)
            z_pred_seq = model(z_context, a_context, z_t, a_t, a_seq, horizon)
            loss = F.mse_loss(z_pred_seq, z_next_seq)
            losses.append(loss.item())
    model.train()
    return np.mean(losses) if losses else float('inf')

def train(resume_path=None, start_epoch=0):
    # Hyperparameters
    context_len = 3
    horizon_len = 3
    batch_size = 32
    embed_dim = 384  # DINOv2-base
    num_patches = 200
    action_dim = 3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    writer = SummaryWriter('car-racing/runs/transition_model')
    dataset = ActionDataset('car-racing/World-Model/action_data.csv', context_len=context_len, horizon_len=horizon_len)
    # Split: 90% train, 10% val
    val_ratio = 0.15
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TransitionViT(embed_dim, num_patches, action_dim, context_len)
    model = nn.DataParallel(model)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    best_val_loss = float('inf')
    global_step = 0
    train_loss_per_epoch = []
    val_loss_per_epoch = []

    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        global_step = checkpoint.get('global_step', 0)

    for epoch in range(start_epoch, 20):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        epoch_train_losses = []

        for batch in pbar:
            z_context = batch['z_context'].to(device)
            a_context = batch['a_context'].to(device)
            z_t = batch['z_t'].to(device)
            a_t = batch['a_t'].to(device)
            z_next_seq = batch['z_next_seq'].to(device)
            a_seq = batch['a_seq'].to(device)
            # print(z_context.shape, a_context.shape, z_t.shape, a_t.shape, z_next_seq.shape, a_seq.shape)
            z_pred_seq = model(z_context, a_context, z_t, a_t, a_seq, horizon=horizon_len)
            loss = F.mse_loss(z_pred_seq, z_next_seq)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            writer.add_scalar('Loss/train', loss.item(), global_step)
            global_step += 1
            pbar.set_postfix({'loss': loss.item()})
            epoch_train_losses.append(loss.item())

        horizon_len=3
        print(horizon_len)
        epoch_train_loss = np.mean(epoch_train_losses)
        train_loss_per_epoch.append(epoch_train_loss)
        print(f"Epoch {epoch}: train_loss={epoch_train_loss:.4f}")

        # Validation and checkpoint every 3 epochs
        if (epoch + 1) % 1 == 0:
            val_loss = validate(model, val_loader, device, horizon=1)
            val_loss_per_epoch.append(val_loss)
            writer.add_scalar('Loss/val', val_loss, global_step)
            print(f"Epoch {epoch}: val_loss={val_loss:.4f}")
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = 'car-racing/runs/transition_model/best_mode_c3_h3.pth'
                torch.save(model.state_dict(), best_path)
                print(f"Best model saved to {best_path}")
        else:
            # To keep val_loss_per_epoch aligned, append None for epochs without validation
            val_loss_per_epoch.append(None)
        # scheduler.step()
            # --- PLOT & SAVE LOSS GRAPHS ---
        os.makedirs('car-racing/runs/transition_model', exist_ok=True)
        epochs = np.arange(start_epoch, start_epoch + len(train_loss_per_epoch))
        plt.figure(figsize=(10,6))
        plt.plot(epochs, train_loss_per_epoch, label='Train Loss')
        # For val loss, only plot on epochs where it was computed
        val_epochs = [i for i, v in enumerate(val_loss_per_epoch) if v is not None]
        val_losses = [v for v in val_loss_per_epoch if v is not None]
        plt.plot([epochs[i] for i in val_epochs], val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.ylim(0,0.1)
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig('car-racing/runs/transition_model/loss_curve_context_3_horizon_5.png')
        plt.close()
        # Save the final model after every 5 epoch
        if (epoch + 1) % 2 == 0:
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'best_val_loss': best_val_loss,
                'global_step': global_step,
            }, f'car-racing/runs/transition_model/transition_model_c3_h3.pth')
            writer.close()



    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    train(resume_path=args.resume)