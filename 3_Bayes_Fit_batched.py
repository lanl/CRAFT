"""
CRAFT Bayesian Parameter Fitting Script - Batched Optimized Version
Performs MCMC sampling using either Adaptive MCMC or DREAM algorithm
with batched model evaluation for CPU/GPU acceleration
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from config_utils import get_bayes_settings
import warnings
warnings.filterwarnings('ignore')

# Import optimized batched functions
from bayes_functions_batched import (
    log_prob_batched,
    log_prob_single,
    Loadmodels,
    CleanScaleObs,
    TestLL,
    AdaptiveMCMC,
    DREAMSamplerBatched,
    DREAMSampler,
    build_obs_configs,
    compile_tf_models,
    bounce_vectorized,
)

# Set working directory to script location
script_path = os.path.abspath(__file__)
script_directory = os.path.dirname(script_path)
os.chdir(script_directory)

# ============================================================================
# LOAD CONFIGURATION
# ============================================================================

print("="*70)
print("CRAFT Bayesian Parameter Fitting (Batched Optimized)")
print("="*70)

# Load settings from XML config file
Settings = get_bayes_settings()
print(Settings)
initialpos = int(Settings.loc['initialpos', 'value'])
model_type = Settings.loc['model_type', 'value']
steps = int(Settings.loc['steps', 'value'])
adapt_interval = int(Settings.loc['adapt_interval', 'value'])
burnin = int(Settings.loc['burnin', 'value'])
Model_List = eval(Settings.loc['Model_List', 'value'])
Scaler_List = eval(Settings.loc['Scaler_List', 'value'])
Obs_List = eval(Settings.loc['Obs_List', 'value'])
list1 = eval(Settings.loc['list1', 'value'])
samples_file = Settings.loc['samples_file', 'value']
obsfile = Settings.loc['obsfile', 'value']
output_file = Settings.loc['output_file', 'value']

fit_order= Settings.loc['fit_order', 'value']

# Device selection: 'cpu' or 'gpu'
device = Settings.loc['device', 'value'] if 'device' in Settings.index else 'cpu'
use_batched =True  #Settings.loc['use_batched', 'value'].lower() == 'true' if 'use_batched' in Settings.index else True
compile_xla =True#  Settings.loc['compile_xla', 'value'].lower() == 'true' if 'compile_xla' in Settings.index else True

print(f"Computation device: {device.upper()}")
print(f"Batched evaluation: {use_batched}")
print(f"XLA compilation: {compile_xla}")

print(f"\nSettings loaded from XML configuration")
print(f"  Samples file: {samples_file}")
print(f"  Observations file: {obsfile}")
print(f"  Output file: {output_file}")

# ============================================================================
# LOAD DATA
# ============================================================================

samples = pd.read_csv(samples_file)

Emdir = "data/Models/"
Varset = pd.read_csv("diag/"+fit_order)

if (model_type == "Xiulin_nn") | (model_type == "Xiulin_rf"):
    Varset = Varset.iloc[:, 1].values
    indices_to_delete = np.where(Varset == "case")[0]
    Varset2 = np.delete(Varset, indices_to_delete)
    indices_to_delete = np.where(Varset2 == "Year")[0]
    Varset2 = np.delete(Varset2, indices_to_delete)
    indices_to_delete = np.where(Varset2 == "pft")[0]
    Varset2 = np.delete(Varset2, indices_to_delete)
    indices_to_delete = np.where(Varset2 == "dbh")[0]
    Varset2 = np.delete(Varset2, indices_to_delete)
    samples_sub = samples[Varset2]
    scaler_pars = StandardScaler().fit(samples_sub.values)
    samples_scale = scaler_pars.transform(samples_sub)
    Names = pd.concat([pd.Series(["case","Year", "pft","dia"]),pd.Series(samples_sub.columns)])
    Names2 = np.nan

else:
    Varset = Varset.iloc[:, 1].values
    indices_to_delete = np.where(Varset == "month")[0]
    Varset2 = np.delete(Varset, indices_to_delete)
    indices_to_delete = np.where(Varset2 == "year")[0]
    Varset2 = np.delete(Varset2, indices_to_delete)
    indices_to_delete = np.where(Varset2 == "DOY")[0]
    Varset2 = np.delete(Varset2, indices_to_delete)
    samples_sub = samples[Varset2]
    scaler_pars = StandardScaler().fit(samples_sub.values)
    samples_scale = scaler_pars.transform(samples_sub)
    Names = pd.concat([pd.Series(samples_sub.columns), pd.Series(["year", "month"])])
    Names2 = pd.concat([pd.Series(samples_sub.columns), pd.Series(["year", "DOY"])])

print(f"\nParameters to estimate: {Varset2}")

# Load and prepare observations
Obs_save = pd.read_csv(obsfile).iloc[:, 1:]
print(f"\nObservation data loaded:")
print(Obs_save.head())
Obs_save, obli = CleanScaleObs(Obs_save, list1, model_type)
print(Obs_save)
dims = len(Varset2)
S = np.repeat(1, dims)

# ============================================================================
# LOAD MODELS (with XLA compilation)
# ============================================================================

print("\n" + "="*70)
print("Loading Emulator Models")
print("="*70)

LOADIN = True
if LOADIN:
    regrli, scarleri = Loadmodels(LOADIN, Emdir, Model_List, Scaler_List, model_type, compile_xla=compile_xla)

# ============================================================================
# PRE-COMPUTE OBSERVATION CONFIGS & BOUNDS
# ============================================================================

print("\n" + "="*70)
print("Pre-computing Observation Configurations")
print("="*70)

# Pre-compute parameter bounds for vectorized checking
param_bounds = np.zeros((dims, 2), dtype=np.float32)
for t in range(dims):
    param_bounds[t, 0] = samples[Varset2[t]].min()
    param_bounds[t, 1] = samples[Varset2[t]].max()

# Build observation configs (eliminates pandas ops from hot path)
obs_configs = build_obs_configs(
    Obs_save=Obs_save,
    Obs_List=Obs_List,
    Model_List=Model_List,
    Scaler_List=Scaler_List,
    regrli=regrli,
    scarlerli=scarleri,
    obli=obli,
    Varset=Varset if 'Varset' in locals() else np.array([]),
    Varset2=Varset2
)

print(f"Pre-computed {len(obs_configs)} observation set configurations")

# ============================================================================
# DEFINE LOG PROBABILITY WRAPPERS
# ============================================================================

# Single-chain wrapper (for Adaptive MCMC and outlier replacement)
def log_prob_wrapper_single(x):
    """Wrapper for single-chain log_prob using pre-computed configs"""
    return log_prob_single(
        x, scaler_pars, Varset2, samples,
        obs_configs, param_bounds, device
    )

# Batched wrapper (for DREAM batched evaluation)
def log_prob_wrapper_batched(X):
    """Wrapper for batched log_prob using pre-computed configs"""
    return log_prob_batched(
        X, scaler_pars, Varset2, samples,
        obs_configs, param_bounds, device
    )

# ============================================================================
# TEST LOG LIKELIHOOD
# ============================================================================

print("\n" + "="*70)
print("Testing Log Likelihood at Initial Position")
print("="*70)

initial_position = samples_sub.iloc[[initialpos]].values.flatten()
initial_scaled = scaler_pars.transform(initial_position.reshape(1, -1)).flatten()
Logl = log_prob_wrapper_single(initial_scaled)
print(f"Initial log-likelihood: {Logl}")

# ============================================================================
# RUN MCMC SAMPLING
# ============================================================================

sampler_method = Settings.loc['sampler_method', 'value'].lower()
print(f"\n{'='*70}")
print(f"MCMC Sampler: {sampler_method.upper()}")
print(f"{'='*70}\n")

if sampler_method == 'dream':
    # ========================================================================
    # DREAM SAMPLER - BATCHED VERSION
    # ========================================================================
    
    dream_n_chains = int(Settings.loc['dream_n_chains', 'value'])
    dream_delta = int(Settings.loc['dream_delta', 'value'])
    dream_c = float(Settings.loc['dream_c', 'value'])
    dream_c_star = float(Settings.loc['dream_c_star', 'value'])
    dream_n_crossover = int(Settings.loc['dream_n_crossover', 'value'])
    dream_p_gamma_unity = float(Settings.loc['dream_p_gamma_unity', 'value'])
    dream_thin = int(Settings.loc['dream_thin', 'value'])
    
    print(f"DREAM Configuration:")
    print(f"  Number of chains: {dream_n_chains}")
    print(f"  Delta (chain pairs): {dream_delta}")
    print(f"  Total iterations: {steps}")
    print(f"  Burnin: {burnin}")
    print(f"  Thinning: {dream_thin}")
    print(f"  Batched evaluation: {use_batched}")
    print(f"  Device: {device.upper()}")
    print(f"\n~~~~~~~~~~Beginning DREAM sampling~~~~~~~~~~~~~~~~~~~~~~~")
    
    # Initialize chains from samples
    if dream_n_chains <= len(samples_sub):
        initial_positions = samples_sub.sample(dream_n_chains, random_state=42).values
    else:
        base_samples = samples_sub.sample(dream_n_chains, replace=True, random_state=42).values
        noise = np.random.randn(dream_n_chains, dims) * 0.01
        initial_positions = base_samples + noise
    
    # Scale initial positions
    initial_positions_scaled = scaler_pars.transform(initial_positions)
    
    if use_batched:
        # Use OPTIMIZED BATCHED DREAM sampler
        sampler = DREAMSamplerBatched(
            log_posterior_batched=log_prob_wrapper_batched,
            log_posterior_single=log_prob_wrapper_single,
            n_chains=dream_n_chains,
            n_params=dims,
            delta=dream_delta,
            c=dream_c,
            c_star=dream_c_star,
            n_crossover=dream_n_crossover,
            p_gamma_unity=dream_p_gamma_unity,
            device=device
        )
    else:
        # Use ORIGINAL DREAM sampler (for comparison)
        def log_posterior_dream(params):
            x_scaled = scaler_pars.transform(params.reshape(1, -1)).flatten()
            return log_prob_wrapper_single(x_scaled)
        
        sampler = DREAMSampler(
            log_posterior=log_posterior_dream,
            n_chains=dream_n_chains,
            n_params=dims,
            delta=dream_delta,
            c=dream_c,
            c_star=dream_c_star,
            n_crossover=dream_n_crossover,
            p_gamma_unity=dream_p_gamma_unity
        )
    
    sampler.initialize_chains(initial_positions=initial_positions_scaled)
    
    # Run DREAM
    samples_dream, log_posts_dream = sampler.run(
        n_iterations=steps,
        burnin=burnin,
        thin=dream_thin,
        verbose=True
    )
    
    # Convert to DataFrame and save
    Fixedlog = pd.DataFrame(scaler_pars.inverse_transform(samples_dream), columns=Varset2)
    Fixedlog['log_posterior'] = log_posts_dream
    Fixedlog.to_csv(output_file, index=False)
    
    print(f"\nDREAM sampling completed!")
    print(f"Total posterior samples: {len(Fixedlog)}")
    print(f"Results saved to: {output_file}")
    
elif sampler_method == 'adaptive':
    # ========================================================================
    # ADAPTIVE MCMC (uses single-chain evaluation)
    # ========================================================================
    print(f"Adaptive MCMC Configuration:")
    print(f"  Total iterations: {steps}")
    print(f"  Adaptation interval: {adapt_interval}")
    print(f"  Burnin: {burnin}")
    print(f"\n~~~~~~~~~~Beginning Adaptive MCMC sampling~~~~~~~~~~~~~~~~~~~~~~~")
    
    par_cov_matrix = np.outer(S, S)
    log = AdaptiveMCMC(
        par_cov_matrix,
        steps,
        adapt_interval,
        burnin,
        dims,
        samples_sub.iloc[[initialpos]].T,
        log_prob_wrapper_single,
        regrli,
        scarleri,
        scaler_pars,
        samples_scale,
        benchmark="bm.csv"
    )
    
    Fixedlog = pd.DataFrame(scaler_pars.inverse_transform(log.T))
    Fixedlog.to_csv(output_file)
    
    print(f"\nAdaptive MCMC sampling completed!")
    print(f"Results saved to: {output_file}")
    
else:
    raise ValueError(f"Unknown sampler method: {sampler_method}. Choose 'adaptive' or 'dream'.")

print(f"\n{'='*70}")
print("MCMC Sampling Complete!")
print(f"{'='*70}")