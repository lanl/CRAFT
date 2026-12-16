"""
Benchmark script to compare original vs batched DREAM sampler performance.
Tests both CPU (Random Forest) and GPU (Neural Network) model evaluation.
"""

import numpy as np
import pandas as pd
import time
import os
import sys
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bayes_functions import DREAMSampler as DREAMSamplerOriginal
from bayes_functions_batched import (
    DREAMSamplerBatched, 
    log_prob_batched,
    log_prob_single
)


def create_dummy_models(model_type: str, n_features: int, n_models: int = 3):
    """Create dummy models for benchmarking"""
    models = {}
    scalers = {}
    
    if model_type == 'rf':
        # Create Random Forest models
        for i in range(n_models):
            rf = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42+i)
            # Train on dummy data
            X_train = np.random.randn(100, n_features)
            y_train = np.random.randn(100)
            rf.fit(X_train, y_train)
            models[f'model_{i}'] = {'model': rf, 'type': 'rf'}
            scalers[f'scaler_{i}'] = StandardScaler().fit(X_train)
    else:
        # Create simple TensorFlow models
        for i in range(n_models):
            model = keras.Sequential([
                keras.layers.Dense(32, activation='relu', input_shape=(n_features,)),
                keras.layers.Dense(16, activation='relu'),
                keras.layers.Dense(1)
            ])
            model.compile(optimizer='adam', loss='mse')
            # Train on dummy data
            X_train = np.random.randn(100, n_features).astype('float32')
            y_train = np.random.randn(100, 1).astype('float32')
            model.fit(X_train, y_train, epochs=2, verbose=0)
            models[f'model_{i}'] = {'model': model, 'type': 'nn'}
            scalers[f'scaler_{i}'] = StandardScaler().fit(X_train)
    
    return models, scalers


def dummy_log_prob_single(regrli, scarleri, x, *args):
    """Dummy single-chain log_prob for benchmarking"""
    # Simulate model evaluation time
    total_ll = 0
    for i, (name, model_info) in enumerate(regrli.items()):
        regr = model_info['model']
        model_type = model_info['type']
        scaler = scarleri[f'scaler_{i}']
        
        x_scaled = scaler.transform(x.reshape(1, -1))
        
        if model_type == 'rf':
            pred = regr.predict(x_scaled)
        else:
            pred = regr.predict(x_scaled, verbose=0).flatten()
        
        # Dummy likelihood
        total_ll += -np.sum((pred - 0.5)**2)
    
    return total_ll


def dummy_log_prob_batched(regrli, scarleri, X, *args, device='cpu'):
    """Dummy batched log_prob for benchmarking"""
    n_chains = X.shape[0]
    total_ll = np.zeros(n_chains)
    
    for i, (name, model_info) in enumerate(regrli.items()):
        regr = model_info['model']
        model_type = model_info['type']
        scaler = scarleri[f'scaler_{i}']
        
        X_scaled = scaler.transform(X)
        
        if model_type == 'rf':
            preds = regr.predict(X_scaled)
        else:
            if device == 'gpu':
                with tf.device('/GPU:0'):
                    preds = regr.predict(X_scaled, verbose=0).flatten()
            else:
                preds = regr.predict(X_scaled, verbose=0).flatten()
        
        # Dummy likelihood (vectorized)
        total_ll += -np.sum((preds.reshape(n_chains, -1) - 0.5)**2, axis=1)
    
    return total_ll


def benchmark_sampler(sampler_class, log_prob_func, n_chains, n_params, n_iterations, 
                      device='cpu', **kwargs):
    """Benchmark a sampler"""
    # Create initial positions
    initial_positions = np.random.randn(n_chains, n_params) * 0.1
    
    # Initialize sampler
    if sampler_class == DREAMSamplerBatched:
        sampler = sampler_class(
            log_posterior_batched=lambda X: log_prob_func(None, None, X, device=device),
            log_posterior_single=lambda x: log_prob_func(None, None, x),
            n_chains=n_chains,
            n_params=n_params,
            device=device,
            **kwargs
        )
    else:
        sampler = sampler_class(
            log_posterior=lambda x: log_prob_func(None, None, x),
            n_chains=n_chains,
            n_params=n_params,
            **kwargs
        )
    
    sampler.initialize_chains(initial_positions=initial_positions)
    
    # Run benchmark
    start_time = time.time()
    samples, log_posts = sampler.run(
        n_iterations=n_iterations,
        burnin=0,
        thin=1,
        verbose=False
    )
    elapsed = time.time() - start_time
    
    # Calculate stats
    total_evaluations = n_chains * n_iterations
    evals_per_sec = total_evaluations / elapsed
    
    return {
        'time': elapsed,
        'total_evaluations': total_evaluations,
        'evals_per_sec': evals_per_sec,
        'acceptance_rate': np.mean(sampler.acceptance_rate)
    }


def run_benchmarks():
    """Run comprehensive benchmarks"""
    print("="*70)
    print("DREAM Sampler Benchmark: Original vs Batched")
    print("="*70)
    
    # Configuration
    n_chains_list = [3, 5, 10, 20]
    n_params = 10
    n_iterations = 200  # Reduced for quick benchmarking
    n_models = 3
    n_features = 10
    
    # Check GPU availability
    gpu_available = len(tf.config.list_physical_devices('GPU')) > 0
    print(f"\nGPU Available: {gpu_available}")
    if gpu_available:
        print(f"GPU Devices: {tf.config.list_physical_devices('GPU')}")
    
    results = []
    
    for model_type in ['rf', 'nn']:
        print(f"\n{'='*70}")
        print(f"Model Type: {model_type.upper()}")
        print(f"{'='*70}")
        
        # Create models
        regrli, scarleri = create_dummy_models(model_type, n_features, n_models)
        
        device = 'gpu' if (model_type == 'nn' and gpu_available) else 'cpu'
        print(f"Using device: {device.upper()}")
        
        for n_chains in n_chains_list:
            print(f"\n--- Chains: {n_chains} ---")
            
            # Benchmark Original
            print("  Running Original DREAM...")
            try:
                orig_result = benchmark_sampler(
                    DREAMSamplerOriginal,
                    dummy_log_prob_single,
                    n_chains, n_params, n_iterations,
                    delta=min(3, n_chains//2),
                    c=0.1
                )
                print(f"    Time: {orig_result['time']:.2f}s, "
                      f"Evals/sec: {orig_result['evals_per_sec']:.1f}")
            except Exception as e:
                print(f"    Error: {e}")
                orig_result = None
            
            # Benchmark Batched
            print("  Running Batched DREAM...")
            try:
                batched_result = benchmark_sampler(
                    DREAMSamplerBatched,
                    dummy_log_prob_batched,
                    n_chains, n_params, n_iterations,
                    device=device,
                    delta=min(3, n_chains//2),
                    c=0.1
                )
                print(f"    Time: {batched_result['time']:.2f}s, "
                      f"Evals/sec: {batched_result['evals_per_sec']:.1f}")
            except Exception as e:
                print(f"    Error: {e}")
                batched_result = None
            
            # Compare
            if orig_result and batched_result:
                speedup = orig_result['time'] / batched_result['time']
                print(f"    Speedup: {speedup:.2f}x")
                results.append({
                    'model_type': model_type,
                    'device': device,
                    'n_chains': n_chains,
                    'orig_time': orig_result['time'],
                    'batched_time': batched_result['time'],
                    'speedup': speedup,
                    'orig_evals_sec': orig_result['evals_per_sec'],
                    'batched_evals_sec': batched_result['evals_per_sec']
                })
    
    # Print summary
    print("\n" + "="*70)
    print("BENCHMARK SUMMARY")
    print("="*70)
    print(f"{'Model':<8} {'Device':<6} {'Chains':<6} {'Original(s)':<12} {'Batched(s)':<12} {'Speedup':<8}")
    print("-"*70)
    for r in results:
        print(f"{r['model_type']:<8} {r['device']:<6} {r['n_chains']:<6} "
              f"{r['orig_time']:<12.2f} {r['batched_time']:<12.2f} {r['speedup']:<8.2f}")
    
    return results


if __name__ == "__main__":
    results = run_benchmarks()