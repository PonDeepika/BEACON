"""BEACON hyperparameters."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ── Model, losses and optimisation ────────────────────────────────────────────────────────────
    t_obs_months: float = 6.0          # encoding window [0, T_obs]
    # GRU-D hidden state h_t in R^40
    hidden_dim: int = 40
    latent_dim: int = 8
    ctx_dim: int = 16
    router_hidden: int = 16
    ode_mlp_hidden: int = 32
    ode_method: str = 'dopri5'
    rtol: float = 1e-3
    atol: float = 1e-4
    readout_hidden: int = 32
    # epsilon of the trajectory consistency loss
    con_eps: float = 1e-6
    # loss weights
    lambda_e: float = 1.0     
    lambda_i: float = 1.0    
    lambda_a: float = 2.0      
    lambda_c: float = 1.0     
    lambda_d: float = 1.0     
    lambda_C: float = 3.0     
    lambda_B: float = 0.5     
    w_con: float = 0.5        
    w_ali: float = 0.5        
    # dropout on the MoCA readout and on the parent inputs of the ODE drive terms
    moca_dropout: float = 0.2
    parent_dropout: float = 0.15
    # optimisation
    lr: float = 3e-4
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    batch_size: int = 32
    max_epochs: int = 300
    patience: int = 40         # early stopping on validation MoCA MAE (teacher and student)
    seed: int = 1000

    # ── Implementation settings ───────────────────────────────────────────────────────────────────
    time_scale: float = 100.0         
    grud_decay_init: float = 0.1      
    scale_init: float = 2.0           
    scale_raw_min: float = 0.5        
    driver_weight_shift: float = -3.0     
    readout_weight_shift: float = -2.5    
    readout_raw_range: tuple = (-3.0, 1.0)  
    aux_weight_shift: float = -1.0    
    parent_std_momentum: float = 0.05     
    parent_std_floor: float = 0.1
    balanced_fraction: float = 0.5    # share of each training batch with >= 1 MoCA after the window

    def to_dict(self):
        return asdict(self)
