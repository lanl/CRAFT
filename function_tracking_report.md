# Function Tracking Report

Generated at: 2026-07-09T13:40:36.266734
Project Root: C:\Users\345578\Documents\GitHub\CRAFT
Tracked Modules: config_utils, function_tracker_agent, 2_Emulat_fitting, setup_venv, bayes_functions

## Functions Tracked

### 2_Emulat_fitting.build_nn_model
- **Module**: 2_Emulat_fitting
- **Signature**: (input_shape, layer_sizes=[64, 32, 1], activations='relu', dropouts=0, l1=0, l2=0, optimizer='adam', loss='mse')
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\2_Emulat_fitting.py:94
- **Docstring**: Build a neural network model with the specified architecture...

### 2_Emulat_fitting.learn
- **Module**: 2_Emulat_fitting
- **Signature**: (x, y, save, filename, model_type='rf', nn_config=None)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\2_Emulat_fitting.py:137

### 2_Emulat_fitting.plotout
- **Module**: 2_Emulat_fitting
- **Signature**: (regr, X_test, y_test, Title, model_type='rf')
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\2_Emulat_fitting.py:16

### bayes_functions.AdaptiveMCMC
- **Module**: bayes_functions
- **Signature**: (par_cov_matrix, steps, adapt_interval, burnin, dim, x_1, log_prob_func, regrli, scarleri, scaler_pars, samples_scale, benchmark='./save.csv')
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:385
- **Docstring**: Adaptive MCMC sampler...

### bayes_functions.CleanScaleObs
- **Module**: bayes_functions
- **Signature**: (Obs_save, list1, model_type)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:314
- **Docstring**: Clean and scale observation data...

### bayes_functions.Loadmodels
- **Module**: bayes_functions
- **Signature**: (LOADIN, EmDir, Model_List, Scaler_List, model_type)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:246
- **Docstring**: Load emulator models and scalers...

### bayes_functions.TestLL
- **Module**: bayes_functions
- **Signature**: (regrli, scarleri, initialpos, samples_sub, scaler_pars, log_prob_func)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:355
- **Docstring**: Test log likelihood calculation at a specific position...

### bayes_functions.acceptance
- **Module**: bayes_functions
- **Signature**: (x_likelihood, x_new_likelihood)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:221
- **Docstring**: Metropolis-Hastings acceptance criterion...

### bayes_functions.bounce
- **Module**: bayes_functions
- **Signature**: (newproposed, samples_scale)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:199
- **Docstring**: Bounce all parameters back into bounds...

### bayes_functions.boundby
- **Module**: bayes_functions
- **Signature**: (single, min, max)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:167
- **Docstring**: Bounce parameter back into bounds if it goes outside...

### bayes_functions.log_prob
- **Module**: bayes_functions
- **Signature**: (regrli, scarlerli, x, scaler_pars, Varset2, samples, Model_List, Scaler_List, Obs_List, Obs_save, Varset, Names, Names2, obli)
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\bayes_functions.py:19
- **Docstring**: Calculate the log probability of a given set of parameters....

### config_utils.get_bayes_settings
- **Module**: config_utils
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\config_utils.py:145
- **Docstring**: Read Bayes settings from the XML configuration file....

### config_utils.get_cleaning_metadata
- **Module**: config_utils
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\config_utils.py:20
- **Docstring**: Read cleaning metadata from the XML configuration file....

### config_utils.get_emulator_metadata
- **Module**: config_utils
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\config_utils.py:41
- **Docstring**: Read emulator metadata from the XML configuration file....

### config_utils.get_emulator_settings
- **Module**: config_utils
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\config_utils.py:74
- **Docstring**: Read emulator settings from the XML configuration file....

### config_utils.get_nn_config
- **Module**: config_utils
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\config_utils.py:189
- **Docstring**: Read neural network configuration from the XML configuration file....

### config_utils.read_xml_config
- **Module**: config_utils
- **Signature**: (file_path='config.xml')
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\config_utils.py:7
- **Docstring**: Read the XML configuration file and return the root element....

### function_tracker_agent.main
- **Module**: function_tracker_agent
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\function_tracker_agent.py:308
- **Docstring**: Main function to run the function tracker...

### setup_venv.create_venv
- **Module**: setup_venv
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\setup_venv.py:6

### setup_venv.install_requirements
- **Module**: setup_venv
- **Signature**: ()
- **Return Annotation**: None
- **Source File**: C:\Users\345578\Documents\GitHub\CRAFT\setup_venv.py:9

## Function Calls

### Module: config_utils
- `read_xml_config` calls: parse, getroot
- `get_cleaning_metadata` calls: find, DataFrame, int, read_xml_config
- `get_emulator_metadata` calls: find, DataFrame, reset_index, read_xml_config
- `get_emulator_settings` calls: float, startswith, read_xml_config, len, enumerate, print, find, findall, split, int, DataFrame, append, endswith, strip, range
- `get_bayes_settings` calls: find, DataFrame, set_index, read_xml_config
- `get_nn_config` calls: lower, float, read_xml_config, find, DataFrame, int

### Module: function_tracker_agent
- `__init__` calls: set
- `track_function` calls: repr, print, getfile, signature, str, isoformat, getsourcelines, now, getsource, getdoc, values
- `track_module` calls: track_function, add, dir, print, insert, getattr, isfunction, __import__, print_exc, replace, relpath
- `analyze_function_calls` calls: parse, open, read
- `visit_FunctionDef` calls: generic_visit
- `visit_Call` calls: isinstance, generic_visit, print, visit, append, CallVisitor, str
- `build_relationship_map` calls: exists, items, append, analyze_function_calls
- `save_tracking_data` calls: list, print, open, isoformat, now, build_relationship_map, dump
- `load_tracking_data` calls: load, get, print, open, set
- `check_function_signature_changes` calls: append, get
- `generate_report` calls: build_relationship_map, get, print, open, chr, join, isoformat, items, now, set, split, write
- `main` calls: generate_report, lower, startswith, add_argument, print, len, join, track_module, main, save_tracking_data, exists, replace, endswith, get, load_tracking_data, FunctionTracker, ArgumentParser, parse_args, list, walk, check_function_signature_changes

### Module: 2_Emulat_fitting
- `plotout` calls: legend, isinstance, argsort, mean, print, xlabel, axline, default_rng, sort_values, flatten, hasattr, explainer, barh, arange, redirect_stdout, DataFrame, ylabel, plot, axvline, yticks, figure, Explainer, convert_to_tensor, min, open, sum, zip, astype, list, abs, choice, title, predict, array, savefig, score
- `clip_above_zero` calls: Sequential, add, Input, isinstance, Dropout, compile, enumerate, print, Dense, l1_l2, summary, R2Score, minimum
- `learn` calls: fit, isinstance, get_emulator_metadata, RandomForestRegressor, save, len, print, StandardScaler, unique, int, read_csv, plotout, split, transform, concat, reshape, float, to_dict, EarlyStopping, DataFrame, exists, get_emulator_settings, cache, to_csv, evaluate, dump, range, batch, get, convert_to_tensor, from_tensor_slices, exit, strip, train_test_split, str, astype, get_nn_config, makedirs, list, sample, build_nn_model, append, learn, score

### Module: setup_venv
- `create_venv` calls: create
- `install_requirements` calls: print, join, check_call, create_venv, install_requirements

### Module: bayes_functions
- `log_prob` calls: delete, len, Series, sort_values, flatten, inverse_transform, transform, concat, reset_index, catch_warnings, reshape, where, DataFrame, range, convert_to_tensor, logpdf, min, sum, log, astype, list, abs, simplefilter, predict, sample, max
- `boundby` calls: abs, uniform
- `bounce` calls: list, len, min, max, boundby, range
- `acceptance` calls: uniform, exp
- `Loadmodels` calls: list, load, len, print, FileNotFoundError, join, load_model, range
- `CleanScaleObs` calls: fit, abs, print, array, StandardScaler, log, dropna, to_datetime, transform, astype, reshape
- `TestLL` calls: print, array, flatten, transform, log_prob_func, reshape
- `AdaptiveMCMC` calls: len, print, bounce, tolist, flatten, transform, concat, reshape, eye, DataFrame, to_csv, acceptance, range, zeros, multivariate_normal, log_prob_func, list, cov, array, append
- `__init__` calls: min, max
- `initialize_chains` calls: uniform, zeros, copy, log_posterior, array, ValueError, range
- `generate_crossover_probabilities` calls: uniform, astype, choice, linspace
- `generate_proposal` calls: list, any, range, choice, remove, uniform, zeros, copy, sum, sqrt, normal, generate_crossover_probabilities, reshape
- `metropolis_acceptance` calls: uniform, exp
- `detect_outliers` calls: mean, zeros, len, array, percentile
- `run` calls: any, zeros, detect_outliers, choice, mean, where, log_posterior, metropolis_acceptance, copy, max, generate_proposal, print, array, len, append, ValueError, normal, range
- `get_chain_history` calls: array

## Dependencies

- `parse` is used by: config_utils.read_xml_config, function_tracker_agent.analyze_function_calls
- `getroot` is used by: config_utils.read_xml_config
- `read_xml_config` is used by: config_utils.get_emulator_metadata, config_utils.get_nn_config, config_utils.get_cleaning_metadata, config_utils.get_emulator_settings, config_utils.get_bayes_settings
- `find` is used by: config_utils.get_emulator_metadata, config_utils.get_nn_config, config_utils.get_cleaning_metadata, config_utils.get_emulator_settings, config_utils.get_bayes_settings
- `int` is used by: config_utils.get_emulator_settings, config_utils.get_nn_config, config_utils.get_cleaning_metadata, 2_Emulat_fitting.learn
- `DataFrame` is used by: config_utils.get_emulator_metadata, 2_Emulat_fitting.plotout, bayes_functions.AdaptiveMCMC, 2_Emulat_fitting.learn, bayes_functions.log_prob, config_utils.get_nn_config, config_utils.get_cleaning_metadata, config_utils.get_emulator_settings, config_utils.get_bayes_settings
- `reset_index` is used by: bayes_functions.log_prob, config_utils.get_emulator_metadata
- `findall` is used by: config_utils.get_emulator_settings
- `enumerate` is used by: 2_Emulat_fitting.clip_above_zero, config_utils.get_emulator_settings
- `startswith` is used by: config_utils.get_emulator_settings, function_tracker_agent.main
- `endswith` is used by: config_utils.get_emulator_settings, function_tracker_agent.main
- `strip` is used by: config_utils.get_emulator_settings, 2_Emulat_fitting.learn
- `split` is used by: function_tracker_agent.generate_report, config_utils.get_emulator_settings, 2_Emulat_fitting.learn
- `float` is used by: config_utils.get_emulator_settings, 2_Emulat_fitting.learn, config_utils.get_nn_config
- `range` is used by: bayes_functions.generate_proposal, bayes_functions.AdaptiveMCMC, 2_Emulat_fitting.learn, bayes_functions.log_prob, bayes_functions.initialize_chains, bayes_functions.run, bayes_functions.Loadmodels, config_utils.get_emulator_settings, bayes_functions.bounce
- `len` is used by: bayes_functions.AdaptiveMCMC, function_tracker_agent.main, bayes_functions.log_prob, 2_Emulat_fitting.learn, bayes_functions.detect_outliers, bayes_functions.run, bayes_functions.Loadmodels, config_utils.get_emulator_settings, bayes_functions.bounce
- `append` is used by: bayes_functions.AdaptiveMCMC, function_tracker_agent.check_function_signature_changes, function_tracker_agent.build_relationship_map, 2_Emulat_fitting.learn, bayes_functions.run, function_tracker_agent.visit_Call, config_utils.get_emulator_settings
- `print` is used by: function_tracker_agent.generate_report, function_tracker_agent.load_tracking_data, 2_Emulat_fitting.plotout, function_tracker_agent.track_function, bayes_functions.AdaptiveMCMC, function_tracker_agent.main, function_tracker_agent.track_module, 2_Emulat_fitting.clip_above_zero, 2_Emulat_fitting.learn, bayes_functions.run, bayes_functions.Loadmodels, function_tracker_agent.visit_Call, setup_venv.install_requirements, bayes_functions.TestLL, function_tracker_agent.save_tracking_data, config_utils.get_emulator_settings, bayes_functions.CleanScaleObs
- `set_index` is used by: config_utils.get_bayes_settings
- `lower` is used by: function_tracker_agent.main, config_utils.get_nn_config
- `set` is used by: function_tracker_agent.generate_report, function_tracker_agent.__init__, function_tracker_agent.load_tracking_data
- `signature` is used by: function_tracker_agent.track_function
- `getsource` is used by: function_tracker_agent.track_function
- `str` is used by: function_tracker_agent.track_function, function_tracker_agent.visit_Call, 2_Emulat_fitting.learn
- `repr` is used by: function_tracker_agent.track_function
- `values` is used by: function_tracker_agent.track_function
- `getsourcelines` is used by: function_tracker_agent.track_function
- `getfile` is used by: function_tracker_agent.track_function
- `getdoc` is used by: function_tracker_agent.track_function
- `isoformat` is used by: function_tracker_agent.save_tracking_data, function_tracker_agent.track_function, function_tracker_agent.generate_report
- `now` is used by: function_tracker_agent.save_tracking_data, function_tracker_agent.track_function, function_tracker_agent.generate_report
- `relpath` is used by: function_tracker_agent.track_module
- `replace` is used by: function_tracker_agent.main, function_tracker_agent.track_module
- `insert` is used by: function_tracker_agent.track_module
- `__import__` is used by: function_tracker_agent.track_module
- `dir` is used by: function_tracker_agent.track_module
- `getattr` is used by: function_tracker_agent.track_module
- `isfunction` is used by: function_tracker_agent.track_module
- `track_function` is used by: function_tracker_agent.track_module
- `add` is used by: 2_Emulat_fitting.clip_above_zero, function_tracker_agent.track_module
- `print_exc` is used by: function_tracker_agent.track_module
- `open` is used by: function_tracker_agent.generate_report, function_tracker_agent.analyze_function_calls, 2_Emulat_fitting.plotout, function_tracker_agent.load_tracking_data, function_tracker_agent.save_tracking_data
- `read` is used by: function_tracker_agent.analyze_function_calls
- `generic_visit` is used by: function_tracker_agent.visit_FunctionDef, function_tracker_agent.visit_Call
- `isinstance` is used by: 2_Emulat_fitting.clip_above_zero, function_tracker_agent.visit_Call, 2_Emulat_fitting.learn, 2_Emulat_fitting.plotout
- `CallVisitor` is used by: function_tracker_agent.visit_Call
- `visit` is used by: function_tracker_agent.visit_Call
- `items` is used by: function_tracker_agent.generate_report, function_tracker_agent.build_relationship_map
- `exists` is used by: function_tracker_agent.build_relationship_map, function_tracker_agent.main, 2_Emulat_fitting.learn
- `analyze_function_calls` is used by: function_tracker_agent.build_relationship_map
- `list` is used by: 2_Emulat_fitting.plotout, bayes_functions.AdaptiveMCMC, function_tracker_agent.main, 2_Emulat_fitting.learn, bayes_functions.log_prob, bayes_functions.Loadmodels, function_tracker_agent.save_tracking_data, bayes_functions.generate_proposal, bayes_functions.bounce
- `build_relationship_map` is used by: function_tracker_agent.save_tracking_data, function_tracker_agent.generate_report
- `dump` is used by: function_tracker_agent.save_tracking_data, 2_Emulat_fitting.learn
- `load` is used by: bayes_functions.Loadmodels, function_tracker_agent.load_tracking_data
- `get` is used by: function_tracker_agent.load_tracking_data, function_tracker_agent.check_function_signature_changes, function_tracker_agent.main, 2_Emulat_fitting.learn, function_tracker_agent.generate_report
- `write` is used by: function_tracker_agent.generate_report
- `join` is used by: function_tracker_agent.generate_report, bayes_functions.Loadmodels, function_tracker_agent.main, setup_venv.install_requirements
- `chr` is used by: function_tracker_agent.generate_report
- `ArgumentParser` is used by: function_tracker_agent.main
- `add_argument` is used by: function_tracker_agent.main
- `parse_args` is used by: function_tracker_agent.main
- `FunctionTracker` is used by: function_tracker_agent.main
- `track_module` is used by: function_tracker_agent.main
- `walk` is used by: function_tracker_agent.main
- `save_tracking_data` is used by: function_tracker_agent.main
- `generate_report` is used by: function_tracker_agent.main
- `load_tracking_data` is used by: function_tracker_agent.main
- `check_function_signature_changes` is used by: function_tracker_agent.main
- `main` is used by: function_tracker_agent.main
- `predict` is used by: bayes_functions.log_prob, 2_Emulat_fitting.plotout
- `argsort` is used by: 2_Emulat_fitting.plotout
- `arange` is used by: 2_Emulat_fitting.plotout
- `figure` is used by: 2_Emulat_fitting.plotout
- `barh` is used by: 2_Emulat_fitting.plotout
- `yticks` is used by: 2_Emulat_fitting.plotout
- `array` is used by: 2_Emulat_fitting.plotout, bayes_functions.AdaptiveMCMC, bayes_functions.detect_outliers, bayes_functions.initialize_chains, bayes_functions.run, bayes_functions.get_chain_history, bayes_functions.TestLL, bayes_functions.CleanScaleObs
- `title` is used by: 2_Emulat_fitting.plotout
- `axvline` is used by: 2_Emulat_fitting.plotout
- `score` is used by: 2_Emulat_fitting.learn, 2_Emulat_fitting.plotout
- `savefig` is used by: 2_Emulat_fitting.plotout
- `plot` is used by: 2_Emulat_fitting.plotout
- `xlabel` is used by: 2_Emulat_fitting.plotout
- `ylabel` is used by: 2_Emulat_fitting.plotout
- `axline` is used by: 2_Emulat_fitting.plotout
- `min` is used by: bayes_functions.__init__, bayes_functions.log_prob, bayes_functions.bounce, 2_Emulat_fitting.plotout
- `legend` is used by: 2_Emulat_fitting.plotout
- `sort_values` is used by: bayes_functions.log_prob, 2_Emulat_fitting.plotout
- `convert_to_tensor` is used by: 2_Emulat_fitting.learn, bayes_functions.log_prob, 2_Emulat_fitting.plotout
- `astype` is used by: 2_Emulat_fitting.plotout, 2_Emulat_fitting.learn, bayes_functions.log_prob, bayes_functions.CleanScaleObs, bayes_functions.generate_crossover_probabilities
- `hasattr` is used by: 2_Emulat_fitting.plotout
- `flatten` is used by: bayes_functions.TestLL, bayes_functions.log_prob, bayes_functions.AdaptiveMCMC, 2_Emulat_fitting.plotout
- `default_rng` is used by: 2_Emulat_fitting.plotout
- `choice` is used by: bayes_functions.run, bayes_functions.generate_crossover_probabilities, bayes_functions.generate_proposal, 2_Emulat_fitting.plotout
- `Explainer` is used by: 2_Emulat_fitting.plotout
- `redirect_stdout` is used by: 2_Emulat_fitting.plotout
- `explainer` is used by: 2_Emulat_fitting.plotout
- `mean` is used by: bayes_functions.run, bayes_functions.detect_outliers, 2_Emulat_fitting.plotout
- `abs` is used by: bayes_functions.boundby, bayes_functions.CleanScaleObs, bayes_functions.log_prob, 2_Emulat_fitting.plotout
- `sum` is used by: bayes_functions.generate_proposal, bayes_functions.log_prob, 2_Emulat_fitting.plotout
- `zip` is used by: 2_Emulat_fitting.plotout
- `minimum` is used by: 2_Emulat_fitting.clip_above_zero
- `R2Score` is used by: 2_Emulat_fitting.clip_above_zero
- `Sequential` is used by: 2_Emulat_fitting.clip_above_zero
- `Input` is used by: 2_Emulat_fitting.clip_above_zero
- `Dense` is used by: 2_Emulat_fitting.clip_above_zero
- `l1_l2` is used by: 2_Emulat_fitting.clip_above_zero
- `Dropout` is used by: 2_Emulat_fitting.clip_above_zero
- `compile` is used by: 2_Emulat_fitting.clip_above_zero
- `summary` is used by: 2_Emulat_fitting.clip_above_zero
- `fit` is used by: bayes_functions.CleanScaleObs, 2_Emulat_fitting.learn
- `StandardScaler` is used by: bayes_functions.CleanScaleObs, 2_Emulat_fitting.learn
- `transform` is used by: bayes_functions.AdaptiveMCMC, 2_Emulat_fitting.learn, bayes_functions.log_prob, bayes_functions.TestLL, bayes_functions.CleanScaleObs
- `train_test_split` is used by: 2_Emulat_fitting.learn
- `RandomForestRegressor` is used by: 2_Emulat_fitting.learn
- `reshape` is used by: bayes_functions.AdaptiveMCMC, 2_Emulat_fitting.learn, bayes_functions.log_prob, bayes_functions.TestLL, bayes_functions.generate_proposal, bayes_functions.CleanScaleObs
- `from_tensor_slices` is used by: 2_Emulat_fitting.learn
- `cache` is used by: 2_Emulat_fitting.learn
- `batch` is used by: 2_Emulat_fitting.learn
- `build_nn_model` is used by: 2_Emulat_fitting.learn
- `EarlyStopping` is used by: 2_Emulat_fitting.learn
- `evaluate` is used by: 2_Emulat_fitting.learn
- `makedirs` is used by: 2_Emulat_fitting.learn
- `save` is used by: 2_Emulat_fitting.learn
- `get_emulator_settings` is used by: 2_Emulat_fitting.learn
- `get_emulator_metadata` is used by: 2_Emulat_fitting.learn
- `get_nn_config` is used by: 2_Emulat_fitting.learn
- `to_dict` is used by: 2_Emulat_fitting.learn
- `read_csv` is used by: 2_Emulat_fitting.learn
- `sample` is used by: 2_Emulat_fitting.learn, bayes_functions.log_prob
- `learn` is used by: 2_Emulat_fitting.learn
- `plotout` is used by: 2_Emulat_fitting.learn
- `concat` is used by: bayes_functions.AdaptiveMCMC, 2_Emulat_fitting.learn, bayes_functions.log_prob
- `to_csv` is used by: bayes_functions.AdaptiveMCMC, 2_Emulat_fitting.learn
- `unique` is used by: 2_Emulat_fitting.learn
- `exit` is used by: 2_Emulat_fitting.learn
- `create` is used by: setup_venv.create_venv
- `check_call` is used by: setup_venv.install_requirements
- `create_venv` is used by: setup_venv.install_requirements
- `install_requirements` is used by: setup_venv.install_requirements
- `inverse_transform` is used by: bayes_functions.log_prob
- `catch_warnings` is used by: bayes_functions.log_prob
- `simplefilter` is used by: bayes_functions.log_prob
- `where` is used by: bayes_functions.log_prob, bayes_functions.run
- `delete` is used by: bayes_functions.log_prob
- `log` is used by: bayes_functions.CleanScaleObs, bayes_functions.log_prob
- `Series` is used by: bayes_functions.log_prob
- `logpdf` is used by: bayes_functions.log_prob
- `max` is used by: bayes_functions.__init__, bayes_functions.log_prob, bayes_functions.bounce, bayes_functions.run
- `uniform` is used by: bayes_functions.boundby, bayes_functions.acceptance, bayes_functions.initialize_chains, bayes_functions.metropolis_acceptance, bayes_functions.generate_proposal, bayes_functions.generate_crossover_probabilities
- `boundby` is used by: bayes_functions.bounce
- `exp` is used by: bayes_functions.metropolis_acceptance, bayes_functions.acceptance
- `load_model` is used by: bayes_functions.Loadmodels
- `FileNotFoundError` is used by: bayes_functions.Loadmodels
- `dropna` is used by: bayes_functions.CleanScaleObs
- `to_datetime` is used by: bayes_functions.CleanScaleObs
- `log_prob_func` is used by: bayes_functions.AdaptiveMCMC, bayes_functions.TestLL
- `zeros` is used by: bayes_functions.AdaptiveMCMC, bayes_functions.detect_outliers, bayes_functions.initialize_chains, bayes_functions.run, bayes_functions.generate_proposal
- `cov` is used by: bayes_functions.AdaptiveMCMC
- `eye` is used by: bayes_functions.AdaptiveMCMC
- `tolist` is used by: bayes_functions.AdaptiveMCMC
- `multivariate_normal` is used by: bayes_functions.AdaptiveMCMC
- `bounce` is used by: bayes_functions.AdaptiveMCMC
- `acceptance` is used by: bayes_functions.AdaptiveMCMC
- `ValueError` is used by: bayes_functions.initialize_chains, bayes_functions.run
- `copy` is used by: bayes_functions.generate_proposal, bayes_functions.initialize_chains, bayes_functions.run
- `log_posterior` is used by: bayes_functions.initialize_chains, bayes_functions.run
- `linspace` is used by: bayes_functions.generate_crossover_probabilities
- `remove` is used by: bayes_functions.generate_proposal
- `sqrt` is used by: bayes_functions.generate_proposal
- `generate_crossover_probabilities` is used by: bayes_functions.generate_proposal
- `normal` is used by: bayes_functions.generate_proposal, bayes_functions.run
- `any` is used by: bayes_functions.generate_proposal, bayes_functions.run
- `percentile` is used by: bayes_functions.detect_outliers
- `generate_proposal` is used by: bayes_functions.run
- `metropolis_acceptance` is used by: bayes_functions.run
- `detect_outliers` is used by: bayes_functions.run
