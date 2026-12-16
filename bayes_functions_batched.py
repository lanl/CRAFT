"""
Bayesian Fitting Functions for CRAFT - Batched Version (Optimized)
Contains utility functions for MCMC sampling with batched model evaluation
Supports both CPU (sklearn/numpy) and GPU (TensorFlow) parallelization
Optimizations:
- Pre-computed observation set configurations
- Fully vectorized log-likelihood (no Python loops over chains)
- NumPy arrays over Pandas in hot paths
- XLA compilation for TensorFlow models
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings
import tensorflow as tf
from typing import Callable, Tuple, List, Optional, Union, Dict, Any
warnings.filterwarnings('ignore')

# Enable XLA compilation for TensorFlow
tf.config.optimizer.set_jit(True)


# ============================================================================
# PRE-COMPUTATION: Observation Set Configurations
# ============================================================================

def build_obs_configs(Obs_save: pd.DataFrame, Obs_List: List[str], Model_List: List[str],
                      Scaler_List: List[str], regrli: Dict, scarlerli: Dict, obli: Dict,
                      Varset: np.ndarray, Varset2: np.ndarray) -> List[Dict[str, Any]]:
    """
    Pre-compute all observation set configurations once.
    Eliminates pandas operations, sorting, and column selection from hot path.
    
    Returns list of dicts with pre-computed arrays and metadata.
    """
    configs = []
    
    for i, obs_name in enumerate(Obs_List):
        ob_set = Obs_save[Obs_save["Set"] == obs_name].copy()
        obscaler = obli[obs_name]
        
        # Load model/scaler
        if ob_set["Date"].iloc[0] == "MeanPFT":
            model_info = regrli[Model_List[0]]
            regr = model_info['model']
            model_type = model_info['type']
            scaler = scarlerli[Scaler_List[0]]
        elif ob_set["Date"].iloc[0] == "MeanDIA":
            model_info = regrli[Model_List[1]]
            regr = model_info['model']
            model_type = model_info['type']
            scaler = scarlerli[Scaler_List[1]]
        else:
            model_info = regrli[Model_List[i]]
            regr = model_info['model']
            model_type = model_info['type']
            scaler = scarlerli[Scaler_List[i]]
        
        # Determine observation type and extract time variables
        date_type = ob_set["Date"].iloc[0]
        is_lwp = (obs_name == "LWP_min") or (obs_name == "LWP_max")
        
        if date_type == "MeanPFT":
            my_df = ob_set[["Year", "pft", "dbh", "case"]].reset_index(drop=True)
            indices_to_delete = np.where(Varset == "dbh")[0]
            
        elif date_type == "MeanDIA":
            my_df = ob_set[["Year", "pft", "dbh", "case"]].reset_index(drop=True)
            indices_to_delete = np.where(Varset == "pft")[0]
            
        elif is_lwp:
            my_df = ob_set[["year", "DOY"]].reset_index(drop=True)
            my_df["Year"] = my_df["year"]
            my_df = my_df[["year", "DOY"]]
            ob_set = ob_set.sort_values(["year", "DOY"])
            indices_to_delete = np.where(Varset == "month")[0]
            
        else:
            my_df = ob_set[["year", "month"]].reset_index(drop=True)
            ob_set = ob_set.sort_values(["year", "month"])
            indices_to_delete = np.where(Varset == "DOY")[0]
        
        n_obs = len(my_df)
        VarsetSub = np.delete(Varset, indices_to_delete)
        
        # my_df only has time/observation-specific columns (no parameters yet)
        # Store just those columns - parameters will be inserted at param_indices later
        time_var_cols = [c for c in VarsetSub if c not in Varset2]
        my_arr = my_df[time_var_cols].values.astype(np.float32)  # (n_obs, n_time_features)
        obs_vals = ob_set['obs'].values.astype(np.float32)       # (n_obs,)
        error_vals = ob_set['error'].values.astype(np.float32)   # (n_obs,)
        
        # Pre-compute column indices for parameter variables in VarsetSub
        # VarsetSub = [param_cols..., time_cols...] in final feature vector
        param_indices = []
        time_indices = []
        # Also track which Varset2 parameter index maps to each param_index
        param_var_indices = []  # indices into Varset2
        for j, col in enumerate(VarsetSub):
            if col in Varset2:
                param_indices.append(j)
                param_var_indices.append(np.where(Varset2 == col)[0][0])
            else:
                time_indices.append(j)
        
        param_indices = np.array(param_indices, dtype=np.int32)
        time_indices = np.array(time_indices, dtype=np.int32)
        param_var_indices = np.array(param_var_indices, dtype=np.int32)
        n_params_in_sub = len(param_indices)
        n_time_in_sub = len(time_indices)
        
        # Pre-scale the time-variable portion (constant across chains)
        # But we can't fully pre-scale because parameter scaler != feature scaler
        # Instead, we'll pre-compute the time part and combine in hot path
        
        config = {
            'obs_name': obs_name,
            'model_type': model_type,
            'regr': regr,
            'scaler': scaler,
            'obscaler': obscaler,
            'my_arr': my_arr,                    # (n_obs, n_time_features)
            'obs_vals': obs_vals,                # (n_obs,)
            'error_vals': error_vals,            # (n_obs,)
            'n_obs': n_obs,
            'VarsetSub': VarsetSub,              # column names
            'param_indices': param_indices,      # where params go in feature vector
            'time_indices': time_indices,        # where time vars go
            'param_var_indices': param_var_indices,  # which Varset2 params
            'n_params_in_sub': n_params_in_sub,
            'n_time_in_sub': n_time_in_sub,
            'is_lwp': is_lwp,
            'is_lwp_subsample': (obs_name == "LWPmin") or (obs_name == "LWPmax"),
        }
        configs.append(config)
    
    return configs


def compile_tf_models(regrli: Dict) -> Dict:
    """
    Compile TensorFlow models with XLA for faster inference.
    Modifies regrli in place.
    """
    for name, info in regrli.items():
        if info['type'] == 'nn':
            model = info['model']
            # Compile with XLA
            model.predict = tf.function(
                model.predict, 
                jit_compile=True,
                input_signature=[tf.TensorSpec(shape=[None, model.input_shape[-1]], dtype=tf.float32)]
            )
            info['model'] = model
    return regrli


# ============================================================================
# OPTIMIZED BATCHED LOG PROBABILITY
# ============================================================================

def log_prob_batched(X: np.ndarray, scaler_pars: StandardScaler, 
                     Varset2: np.ndarray, samples: pd.DataFrame,
                     obs_configs: List[Dict], 
                     param_bounds: np.ndarray,
                     device: str = 'cpu') -> np.ndarray:
    """
    Optimized batched log probability.
    
    Parameters:
    -----------
    X : array, shape (n_chains, n_params)
        Input parameters (scaled) for all chains
    scaler_pars : StandardScaler
        Scaler for parameters (inverse transform)
    Varset2 : array
        Parameter variable names
    samples : DataFrame
        Sample data for bounds checking
    obs_configs : List[Dict]
        Pre-computed observation configurations from build_obs_configs()
    param_bounds : array, shape (n_params, 2)
        Pre-computed [min, max] bounds for each parameter
    device : str
        'cpu' or 'gpu'
        
    Returns:
    --------
    array : Log probabilities for each chain, shape (n_chains,)
    """
    n_chains = X.shape[0]
    n_params = X.shape[1]
    
    # Inverse transform all parameters at once
    X_orig = scaler_pars.inverse_transform(X)  # (n_chains, n_params)
    
    # Vectorized bounds check
    bounds_violated = np.any(
        (X_orig < param_bounds[:, 0]) | (X_orig > param_bounds[:, 1]),
        axis=1
    )
    
    # Initialize log likelihoods
    log_likelihoods = np.zeros(n_chains, dtype=np.float32)
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        
        for config in obs_configs:
            n_obs = config['n_obs']
            my_arr = config['my_arr']           # (n_obs, n_time_features) - only time vars
            obs_vals = config['obs_vals']       # (n_obs,)
            error_vals = config['error_vals']   # (n_obs,)
            scaler = config['scaler']
            regr = config['regr']
            model_type = config['model_type']
            obscaler = config['obscaler']
            param_indices = config['param_indices']
            time_indices = config['time_indices']
            param_var_indices = config['param_var_indices']  # which Varset2 params
            n_params_in_sub = config['n_params_in_sub']
            n_time_in_sub = config['n_time_in_sub']
            is_lwp = config['is_lwp']
            
            # Build input matrix: (n_chains * n_obs, n_features)
            # n_features = n_params_in_sub + n_time_in_sub
            total_rows = n_chains * n_obs
            n_features = n_params_in_sub + n_time_in_sub
            
            # Select the correct parameters for this obs set from X_orig (all Varset2 params)
            # param_var_indices maps param position in VarsetSub -> index in Varset2
            X_selected = X_orig[:, param_var_indices]  # (n_chains, n_params_in_sub)
            X_repeated = np.repeat(X_selected, n_obs, axis=0)  # (total_rows, n_params_in_sub)
            
            # Tile time variables for each chain
            # my_arr: (n_obs, n_time_features) -> (total_rows, n_time_features)
            my_tiled = np.tile(my_arr, (n_chains, 1))
            
            # Combine: build full feature array with params at param_indices, time vars at time_indices
            one_arr = np.empty((total_rows, n_features), dtype=np.float32)
            one_arr[:, param_indices] = X_repeated
            one_arr[:, time_indices] = my_tiled
            
            # Scale inputs
            one_scaled = scaler.transform(one_arr)
            
            # Batched model prediction
            if model_type == "rf":
                predicty = regr.predict(one_scaled)
            else:  # Neural network
                one_tensor = tf.convert_to_tensor(one_scaled, dtype=tf.float32)
                if device == 'gpu':
                    with tf.device('/GPU:0'):
                        predicty = regr.predict(one_tensor, verbose=0).flatten()
                else:
                    predicty = regr.predict(one_tensor, verbose=0).flatten()
                predicty = np.maximum(predicty, 0, dtype=np.float32)
            
            if is_lwp:
                predicty = np.abs(predicty)
            
            # Transform predictions
            predicty_scaled = obscaler.transform(
                np.log(predicty + 0.0001, dtype=np.float32).reshape(-1, 1)
            ).flatten().astype(np.float32)
            
            # Reshape to (n_chains, n_obs)
            predicty_reshaped = predicty_scaled.reshape(n_chains, n_obs)
            
            # FULLY VECTORIZED LOG-LIKELIHOOD (no chain loop)
            # norm.logpdf vectorized over chains and observations
            # predicty_reshaped: (n_chains, n_obs), obs_vals: (n_obs,), error_vals: (n_obs,)
            # Result: (n_chains, n_obs) -> sum over axis=1 -> (n_chains,)
            valid = ~bounds_violated
            if np.any(valid):
                # Broadcast: (n_valid, n_obs) - (n_obs,) -> (n_valid, n_obs)
                diff = predicty_reshaped[valid] - obs_vals
                scaled_diff = diff / error_vals
                # logpdf = -0.5 * (log(2*pi) + 2*log(scale) + (x-loc)^2/scale^2)
                # Sum over observations
                ll = -0.5 * np.sum(
                    np.log(2 * np.pi) + 2 * np.log(error_vals) + scaled_diff ** 2,
                    axis=1
                )
                log_likelihoods[valid] += ll
    
    # Set -inf for out-of-bounds chains
    log_likelihoods[bounds_violated] = -np.inf
    
    return log_likelihoods


def log_prob_single(x: np.ndarray, scaler_pars: StandardScaler,
                    Varset2: np.ndarray, samples: pd.DataFrame,
                    obs_configs: List[Dict],
                    param_bounds: np.ndarray,
                    device: str = 'cpu') -> float:
    """Single-chain wrapper for compatibility."""
    return log_prob_batched(
        x.reshape(1, -1), scaler_pars, Varset2, samples,
        obs_configs, param_bounds, device
    )[0]


# ============================================================================
# VECTORIZED BOUNDS HANDLING
# ============================================================================

def bounce_vectorized(newproposed: np.ndarray, param_bounds: np.ndarray) -> np.ndarray:
    """
    Vectorized bounce for all parameters and all chains.
    newproposed: (n_chains, n_params) or (n_params,)
    param_bounds: (n_params, 2) with [min, max]
    """
    newproposed = np.atleast_2d(newproposed)
    n_chains, n_params = newproposed.shape
    
    mins = param_bounds[:, 0]
    maxs = param_bounds[:, 1]
    
    for _ in range(3):  # Max 3 bounces
        # Below minimum
        below = newproposed < mins
        if np.any(below):
            newproposed[below] = mins[np.where(below)[1]] + np.abs(
                mins[np.where(below)[1]] - newproposed[below]
            )
        
        # Above maximum
        above = newproposed > maxs
        if np.any(above):
            newproposed[above] = maxs[np.where(above)[1]] - (
                newproposed[above] - maxs[np.where(above)[1]]
            )
    
    # Final clamp with random uniform for persistent violations
    below = newproposed < mins
    if np.any(below):
        rows, cols = np.where(below)
        newproposed[rows, cols] = np.random.uniform(mins[cols], maxs[cols])
    
    above = newproposed > maxs
    if np.any(above):
        rows, cols = np.where(above)
        newproposed[rows, cols] = np.random.uniform(mins[cols], maxs[cols])
    
    return newproposed.squeeze() if n_chains == 1 else newproposed


# ============================================================================
# OPTIMIZED MODEL LOADING WITH XLA COMPILATION
# ============================================================================

def Loadmodels(LOADIN: bool, EmDir: str, Model_List: List[str], 
               Scaler_List: List[str], model_type: str,
               compile_xla: bool = True) -> Tuple[Dict, Dict]:
    """Load emulator models and scalers with optional XLA compilation."""
    if LOADIN:
        regrli = {}
        scarlerli = {}
        
        for i in range(len(Model_List)):
            variable_name = Model_List[i]
            nn_model_path = os.path.join(EmDir, variable_name + "_nn.keras")
            rf_model_path = os.path.join(EmDir, variable_name + ".joblib")
            
            model_loaded = False
            
            if model_type in ("nn", "Xiulin_nn"):
                try:
                    print(f"Loading neural network model: {nn_model_path}")
                    model = tf.keras.models.load_model(nn_model_path)
                    regrli[Model_List[i]] = {'model': model, 'type': 'nn'}
                    model_loaded = True
                except Exception as e:
                    print(f"Failed to load neural network model: {e}")
            
            if model_type in ("rf", "Xiulin_rf"):
                try:
                    print(f"Loading Random Forest model: {rf_model_path}")
                    model = joblib.load(rf_model_path)
                    regrli[Model_List[i]] = {'model': model, 'type': 'rf'}
                    model_loaded = True
                except Exception as e:
                    print(f"Failed to load Random Forest model: {e}")
            
            if not model_loaded:
                raise FileNotFoundError(f"No model found for {variable_name}")
            
            scalar_path = os.path.join(EmDir, Scaler_List[i] + ".joblib")
            try:
                scarlerli[Scaler_List[i]] = joblib.load(scalar_path)
            except Exception as e:
                print(f"Failed to load scalar: {e}")
                raise FileNotFoundError(f"No scalar found for {Scaler_List[i]}")
        
        if compile_xla and model_type in ("nn", "Xiulin_nn"):
            regrli = compile_tf_models(regrli)
        
        return regrli, scarlerli
    return None, None


# ============================================================================
# OPTIMIZED DATA CLEANING
# ============================================================================

def CleanScaleObs(Obs_save: pd.DataFrame, list1: List[str], model_type: str):
    """Clean and scale observation data"""
    Obs_save['obs'] = Obs_save['obs'].astype("float")
    if model_type not in ("Xiulin_rf", "Xiulin_nn"):
        Obs_save = Obs_save.dropna()
        Obs_save['Date'] = pd.to_datetime(Obs_save["Date"])
        Obs_save["year"] = Obs_save["Date"].dt.year
        Obs_save["month"] = Obs_save["Date"].dt.month
        Obs_save["DOY"] = Obs_save["Date"].dt.dayofyear

    obli = {}
    for var in list1:
        obs_vals = np.array(Obs_save.loc[Obs_save["Set"] == var, 'obs'])
        obs_vals = np.log(np.abs(obs_vals) + 0.0001).reshape(-1, 1)
        scaler = StandardScaler().fit(obs_vals)
        Obs_save.loc[Obs_save["Set"] == var, 'obs'] = scaler.transform(obs_vals)
        obli[var] = scaler
    return Obs_save, obli


# ============================================================================
# ADAPTIVE MCMC (unchanged, uses single-chain)
# ============================================================================

def TestLL(regrli, scarleri, initialpos, samples_sub, scaler_pars, log_prob_func):
    """Test log likelihood calculation at a specific position"""
    initial_position = np.array(samples_sub.iloc[[initialpos]].T)
    print(initial_position)
    Logl = log_prob_func(regrli, scarleri,
                         scaler_pars.transform(np.array(initial_position).flatten().reshape(1, -1)).flatten())
    print(Logl)


def AdaptiveMCMC(par_cov_matrix, steps, adapt_interval, burnin, dim, x_1,
                 log_prob_func, regrli, scarleri, scaler_pars, samples_scale,
                 benchmark="./save.csv"):
    """Adaptive MCMC sampler - uses single-chain evaluation"""
    movelog = pd.DataFrame([])
    acceptlog = pd.DataFrame([])
    scorelog = np.array([])
    namelog = np.array([])
    acceptance_rates = []
    num_adapted_samples = 0
    
    x_1 = scaler_pars.transform(np.array(x_1).flatten().reshape(1, -1)).flatten()
    Logl = log_prob_func(regrli, scarleri, x_1)
    print("~~~~~~~~~~~~~~~~~~~Initial Logliklihood~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    print(Logl)
    
    sum_states = np.zeros(dim)
    outer_product_sum = np.zeros((dim, dim))
    num_adapted_samples = 0
    lag = 0
    plus = 0
    accepted_samples_for_adaptation = []
    Trueburn = burnin + adapt_interval
    
    for time in range(1, steps):
        lag += 1
        if time >= burnin and (time + 1) % adapt_interval == 0 and len(accepted_samples_for_adaptation) > 1:
            par_cov_matrix = (np.cov(np.array(accepted_samples_for_adaptation).T)) * .2
            par_cov_matrix += np.eye(dim) * 1e-6
        
        newproposed = np.random.multivariate_normal(np.array(x_1), par_cov_matrix, size=1).tolist()[0]
        newproposed = bounce(newproposed, pd.DataFrame(samples_scale))
        movelog = pd.concat([movelog, pd.DataFrame(newproposed)], axis=1)
        NewLogl = log_prob_func(regrli, scarleri, np.array(newproposed))
        NewLogl = NewLogl + plus
        
        if time % 200 == 0:
            print("~~~~Timestep~~~~~~~")
            print(time)
            print("Log-likelihood")
            print(Logl)
        
        scorelog = np.append(scorelog, Logl)
        
        if acceptance(Logl, NewLogl):
            Logl = NewLogl - plus
            plus = 0
            lag = 0
            x_1 = newproposed
            accepted_samples_for_adaptation.append(newproposed)
            
            if time > Trueburn:
                acceptlog = pd.concat([acceptlog, pd.DataFrame(newproposed)], axis=1)
        
        if time % 500 == 0:
            pd.DataFrame(movelog).to_csv(benchmark)
            print('##########################################################################################')
            print("Total Accepted")
            print(len(acceptlog.T))
    
    print("Total Accepted")
    print(len(acceptlog.T))
    return movelog


def acceptance(x_likelihood: float, x_new_likelihood: float) -> bool:
    """Metropolis-Hastings acceptance criterion"""
    if x_new_likelihood > x_likelihood:
        return True
    accept = np.random.uniform(0, 1)
    return accept < np.exp(x_new_likelihood - x_likelihood)


def boundby(single: float, min_val: float, max_val: float) -> float:
    """Bounce parameter back into bounds if it goes outside"""
    if single < min_val:
        single = min_val + np.abs(min_val - single)
    if single > max_val:
        single = max_val - (single - max_val)
    if single < min_val:
        single = min_val + np.abs(min_val - single)
    if single > max_val:
        single = max_val - (single - max_val)
    if single > max_val:
        single = np.random.uniform(min_val, max_val)
    if single < min_val:
        single = np.random.uniform(min_val, max_val)
    return single


def bounce(newproposed: np.ndarray, samples_scale: pd.DataFrame) -> np.ndarray:
    """Bounce all parameters back into bounds (original version for AdaptiveMCMC)"""
    for i in range(len(samples_scale.columns)):
        newproposed[i] = boundby(newproposed[i],
                                 samples_scale.iloc[:, i].min(),
                                 samples_scale.iloc[:, i].max())
    return newproposed


# ============================================================================
# OPTIMIZED DREAM SAMPLER WITH VECTORIZED PROPOSALS
# ============================================================================

class DREAMSamplerBatched:
    """
    DREAM Sampler with Batched Evaluation and Vectorized Proposals
    """
    
    def __init__(self, 
                 log_posterior_batched: Callable,
                 log_posterior_single: Callable,
                 n_chains: int = 3,
                 n_params: int = 2,
                 delta: int = 3,
                 c: float = 0.1,
                 c_star: float = 1e-12,
                 n_crossover: int = 3,
                 p_gamma_unity: float = 0.2,
                 device: str = 'cpu'):
        self.log_posterior_batched = log_posterior_batched
        self.log_posterior_single = log_posterior_single
        self.n_chains = max(n_chains, 3)
        self.n_params = n_params
        self.delta = min(delta, n_chains // 2)
        self.c = c
        self.c_star = c_star
        self.n_crossover = n_crossover
        self.p_gamma_unity = p_gamma_unity
        self.device = device
        
        self.chains = None
        self.log_posteriors = None
        self.acceptance_rate = []
        
        # Pre-compute gamma values
        self.gamma_unity = 1.0
        self.gamma_optimal = 2.38 / np.sqrt(2 * self.delta * self.n_params)
        
        # Crossover probability values
        self.crossover_values = np.linspace(1/self.n_crossover, 1.0, self.n_crossover)
        
    def initialize_chains(self, initial_positions: np.ndarray = None, 
                          bounds: List[Tuple[float, float]] = None):
        if initial_positions is not None:
            if initial_positions.shape != (self.n_chains, self.n_params):
                raise ValueError(f"Initial positions must be shape ({self.n_chains}, {self.n_params})")
            self.chains = initial_positions.copy()
        else:
            if bounds is None:
                bounds = [(-5, 5)] * self.n_params
            
            self.chains = np.zeros((self.n_chains, self.n_params))
            for i in range(self.n_params):
                self.chains[:, i] = np.random.uniform(bounds[i][0], bounds[i][1], self.n_chains)
        
        # Batched initial evaluation
        self.log_posteriors = self.log_posterior_batched(self.chains)
        
    def generate_all_proposals_vectorized(self, all_chains: np.ndarray) -> np.ndarray:
        """
        Generate proposals for ALL chains using vectorized operations.
        Much faster than looping over chains.
        """
        n_chains, n_params = all_chains.shape
        proposals = all_chains.copy()
        
        # For each chain, we need delta pairs of OTHER chains
        # Vectorized approach: pre-generate all random choices
        for chain_idx in range(n_chains):
            # Select 2*delta chains from available (excluding current)
            available = np.array([i for i in range(n_chains) if i != chain_idx])
            selected = np.random.choice(available, size=2*self.delta, replace=False)
            chain_pairs = selected.reshape(self.delta, 2)
            
            # Gamma
            gamma = self.gamma_unity if np.random.uniform() < self.p_gamma_unity else self.gamma_optimal
            
            # Crossover mask
            CR = np.random.choice(self.crossover_values)
            CR_mask = (np.random.uniform(0, 1, n_params) <= CR).astype(np.float32)
            
            # Differential evolution step
            de_step = np.sum(all_chains[chain_pairs[:, 0]] - all_chains[chain_pairs[:, 1]], axis=0)
            
            # Epsilon
            epsilon = self.c * np.random.normal(0, 1, n_params)
            
            # Proposal
            update_mask = CR_mask > 0
            if np.any(update_mask):
                proposals[chain_idx, update_mask] += (
                    gamma * de_step[update_mask] + 
                    epsilon[update_mask] + 
                    self.c_star * np.random.normal(0, 1, np.sum(update_mask))
                )
        
        return proposals
    
    def metropolis_acceptance_batched(self, current_log_posts: np.ndarray, 
                                      proposal_log_posts: np.ndarray) -> np.ndarray:
        """Vectorized Metropolis acceptance for all chains"""
        better = proposal_log_posts > current_log_posts
        worse = ~better
        acceptance_probs = np.exp(proposal_log_posts[worse] - current_log_posts[worse])
        random_draws = np.random.uniform(0, 1, np.sum(worse))
        accept_worse = random_draws < acceptance_probs
        
        accepts = np.zeros(self.n_chains, dtype=bool)
        accepts[better] = True
        accepts[worse] = accept_worse
        return accepts
    
    def detect_outliers(self, window: int = 50) -> np.ndarray:
        if len(self.acceptance_rate) < window:
            return np.zeros(self.n_chains, dtype=bool)
        
        recent_accepts = np.array(self.acceptance_rate[-window:])
        chain_accept_rates = recent_accepts.mean(axis=0)
        
        Q1 = np.percentile(chain_accept_rates, 25)
        Q3 = np.percentile(chain_accept_rates, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        return (chain_accept_rates < lower_bound) | (chain_accept_rates > upper_bound)
    
    def run(self, n_iterations: int, burnin: int = 500, 
            thin: int = 1, verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        if self.chains is None:
            raise ValueError("Chains not initialized. Call initialize_chains() first.")
        
        all_chains_history = np.zeros((n_iterations, self.n_chains, self.n_params))
        all_log_posts_history = np.zeros((n_iterations, self.n_chains))
        accepted_per_iteration = np.zeros((n_iterations, self.n_chains))
        
        for iteration in range(n_iterations):
            # Vectorized proposal generation
            proposals = self.generate_all_proposals_vectorized(self.chains)
            
            # BATCHED log posterior evaluation
            proposal_log_posts = self.log_posterior_batched(proposals)
            
            # Vectorized acceptance
            accepts = self.metropolis_acceptance_batched(self.log_posteriors, proposal_log_posts)
            
            # Update accepted chains
            self.chains[accepts] = proposals[accepts]
            self.log_posteriors[accepts] = proposal_log_posts[accepts]
            
            # Store
            all_chains_history[iteration] = self.chains
            all_log_posts_history[iteration] = self.log_posteriors
            accepted_per_iteration[iteration] = accepts
            self.acceptance_rate.append(accepts)
            
            # Outlier detection
            if iteration > burnin and iteration % 100 == 0:
                outliers = self.detect_outliers()
                if np.any(outliers):
                    good_chains = np.where(~outliers)[0]
                    for outlier_idx in np.where(outliers)[0]:
                        replacement_idx = np.random.choice(good_chains)
                        self.chains[outlier_idx] = self.chains[replacement_idx] + \
                                                   np.random.normal(0, 0.01, self.n_params)
                        self.log_posteriors[outlier_idx] = self.log_posterior_single(
                            self.chains[outlier_idx]
                        )
            
            if verbose and (iteration + 1) % 100 == 0:
                accept_rate = np.mean(accepted_per_iteration[max(0, iteration-499):iteration+1]) * 100
                print(f"Iteration {iteration + 1}/{n_iterations} - "
                      f"Acceptance: {accept_rate:.3f}% - "
                      f"Mean log-post: {np.mean(self.log_posteriors):.2f}")
        
        # Extract post-burnin samples with thinning
        samples = []
        log_posts = []
        
        for iteration in range(burnin, n_iterations, thin):
            samples.append(all_chains_history[iteration])
            log_posts.append(all_log_posts_history[iteration])
        
        samples = np.vstack(samples).reshape(-1, self.n_params)
        log_posts = np.hstack(log_posts)
        
        final_accept_rate = np.mean(accepted_per_iteration)
        print(f"\nSampling complete! Acceptance: {final_accept_rate:.3f}, Samples: {len(samples)}")
        
        return samples, log_posts
    
    def get_chain_history(self) -> np.ndarray:
        return np.array(self.acceptance_rate)


# ============================================================================
# ORIGINAL DREAM SAMPLER (for comparison)
# ============================================================================

class DREAMSampler:
    """Original DREAM Sampler - evaluates each chain separately"""
    
    def __init__(self, 
                 log_posterior: Callable,
                 n_chains: int = 3,
                 n_params: int = 2,
                 delta: int = 3,
                 c: float = 0.1,
                 c_star: float = 1e-12,
                 n_crossover: int = 3,
                 p_gamma_unity: float = 0.2):
        self.log_posterior = log_posterior
        self.n_chains = max(n_chains, 3)
        self.n_params = n_params
        self.delta = min(delta, n_chains // 2)
        self.c = c
        self.c_star = c_star
        self.n_crossover = n_crossover
        self.p_gamma_unity = p_gamma_unity
        
        self.chains = None
        self.log_posteriors = None
        self.acceptance_rate = []
        
    def initialize_chains(self, initial_positions: np.ndarray = None, 
                          bounds: List[Tuple[float, float]] = None):
        if initial_positions is not None:
            if initial_positions.shape != (self.n_chains, self.n_params):
                raise ValueError(f"Initial positions must be shape ({self.n_chains}, {self.n_params})")
            self.chains = initial_positions.copy()
        else:
            if bounds is None:
                bounds = [(-5, 5)] * self.n_params
            
            self.chains = np.zeros((self.n_chains, self.n_params))
            for i in range(self.n_params):
                self.chains[:, i] = np.random.uniform(bounds[i][0], bounds[i][1], self.n_chains)
        
        self.log_posteriors = np.array([self.log_posterior(chain) for chain in self.chains])
        
    def generate_crossover_probabilities(self) -> np.ndarray:
        crossover_values = np.linspace(1/self.n_crossover, 1.0, self.n_crossover)
        CR = np.random.choice(crossover_values)
        z = np.random.uniform(0, 1, self.n_params)
        return (z <= CR).astype(float)
        
    def generate_proposal(self, chain_idx: int, all_chains: np.ndarray) -> np.ndarray:
        available_chains = list(range(self.n_chains))
        available_chains.remove(chain_idx)
        
        selected = np.random.choice(available_chains, size=2*self.delta, replace=False)
        chain_pairs = selected.reshape(self.delta, 2)
        
        if np.random.uniform() < self.p_gamma_unity:
            gamma = 1.0
        else:
            gamma = 2.38 / np.sqrt(2 * self.delta * self.n_params)
        
        CR_mask = self.generate_crossover_probabilities()
        
        de_step = np.zeros(self.n_params)
        for pair in chain_pairs:
            de_step += all_chains[pair[0]] - all_chains[pair[1]]
        
        epsilon = self.c * np.random.normal(0, 1, self.n_params)
        
        proposal = all_chains[chain_idx].copy()
        update_mask = CR_mask > 0
        
        if np.any(update_mask):
            proposal[update_mask] += (gamma * de_step[update_mask] + 
                                     epsilon[update_mask] + 
                                     self.c_star * np.random.normal(0, 1, np.sum(update_mask)))
        
        return proposal
    
    def metropolis_acceptance(self, current_log_post: float, 
                              proposal_log_post: float) -> bool:
        if proposal_log_post > current_log_post:
            return True
        acceptance_prob = np.exp(proposal_log_post - current_log_post)
        return np.random.uniform() < acceptance_prob
    
    def detect_outliers(self, window: int = 50) -> np.ndarray:
        if len(self.acceptance_rate) < window:
            return np.zeros(self.n_chains, dtype=bool)
        
        recent_accepts = np.array(self.acceptance_rate[-window:])
        chain_accept_rates = recent_accepts.mean(axis=0)
        
        Q1 = np.percentile(chain_accept_rates, 25)
        Q3 = np.percentile(chain_accept_rates, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        return (chain_accept_rates < lower_bound) | (chain_accept_rates > upper_bound)
    
    def run(self, n_iterations: int, burnin: int = 500, 
            thin: int = 1, verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        if self.chains is None:
            raise ValueError("Chains not initialized. Call initialize_chains() first.")
        
        all_chains_history = np.zeros((n_iterations, self.n_chains, self.n_params))
        all_log_posts_history = np.zeros((n_iterations, self.n_chains))
        accepted_per_iteration = np.zeros((n_iterations, self.n_chains))
        
        for iteration in range(n_iterations):
            accepts = np.zeros(self.n_chains, dtype=bool)
            
            for chain_idx in range(self.n_chains):
                proposal = self.generate_proposal(chain_idx, self.chains)
                proposal_log_post = self.log_posterior(proposal)
                
                if self.metropolis_acceptance(self.log_posteriors[chain_idx], 
                                              proposal_log_post):
                    self.chains[chain_idx] = proposal
                    self.log_posteriors[chain_idx] = proposal_log_post
                    accepts[chain_idx] = True
            
            all_chains_history[iteration] = self.chains.copy()
            all_log_posts_history[iteration] = self.log_posteriors.copy()
            accepted_per_iteration[iteration] = accepts
            self.acceptance_rate.append(accepts)
            
            if iteration > burnin and iteration % 100 == 0:
                outliers = self.detect_outliers()
                if np.any(outliers):
                    good_chains = np.where(~outliers)[0]
                    for outlier_idx in np.where(outliers)[0]:
                        replacement_idx = np.random.choice(good_chains)
                        self.chains[outlier_idx] = self.chains[replacement_idx] + \
                                                   np.random.normal(0, 0.01, self.n_params)
                        self.log_posteriors[outlier_idx] = self.log_posterior(self.chains[outlier_idx])
            
            if verbose and (iteration + 1) % 100 == 0:
                accept_rate = np.mean(accepted_per_iteration[max(0, iteration-499):iteration+1]) * 100
                print(f"Iteration {iteration + 1}/{n_iterations} - "
                      f"Acceptance: {accept_rate:.3f}% - "
                      f"Mean log-post: {np.mean(self.log_posteriors):.2f}")
        
        samples = []
        log_posts = []
        
        for iteration in range(burnin, n_iterations, thin):
            for chain_idx in range(self.n_chains):
                samples.append(all_chains_history[iteration, chain_idx])
                log_posts.append(all_log_posts_history[iteration, chain_idx])
        
        samples = np.array(samples)
        log_posts = np.array(log_posts)
        
        final_accept_rate = np.mean(accepted_per_iteration)
        print(f"\nSampling complete! Acceptance: {final_accept_rate:.3f}, Samples: {len(samples)}")
        
        return samples, log_posts
    
    def get_chain_history(self) -> np.ndarray:
        return np.array(self.acceptance_rate)