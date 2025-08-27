import os
import numpy as np
import torch.optim as optim
import torch.nn as nn
from typing import Tuple, List
from sklearn.neighbors import KDTree 
import glob
import importlib.util

from training import single_label_CNN_train_utils, image_regression_CNN_train_utils, resnet_training_utils
from map_elites import common as cm
from pipeline.archive_utils import to_specie
from pipeline.cache_utils import ArchiveCacheManager
from core.utils import get_main_network_class
from descriptors.architectural_diversity import architectural_diversity_score as calc_arch_diversity
from descriptors.Efficiency_ratio import efficiency_ratio as calc_efficiency

def init_archive_pregen(cfg, state: dict, pregen_dir):
    """
    Initialize archive with pre-generated networks, using caching to avoid re-processing.
    """
    
    # Initialize cache manager
    cache_manager = ArchiveCacheManager(cfg)
    
    # Check if cache exists and load it if available
    if cache_manager.cache_exists():
        print(f"\nMAIN: Found existing cache for {cfg.TASK_TYPE} task")
        cached_state = cache_manager.load_cache()
        if cached_state:
            # Preserve the current experiment's path_nets before updating
            current_path_nets = state.get('path_nets')
            
            # Update the state with cached data
            state.update(cached_state)
            
            # Restore the current experiment's path_nets
            if current_path_nets:
                state['path_nets'] = current_path_nets
            
            print(f"MAIN: Successfully loaded cached archive with {len(state['nets_archive'])} networks")
            
            # Re-load network instances from their file paths
            print("MAIN: Re-loading network instances from cached file paths")
            for niche_key, species in state['nets_archive'].items():
                if species.x is None and hasattr(species, 'net_path') and species.net_path:
                    try:
                        # Load the network class from the file path
                        net_class = get_main_network_class(species.net_path)
                        if net_class is None:
                            print(f"Warning: Could not load network class from {species.net_path}")
                            continue
                        
                        # Instantiate the network with appropriate parameters
                        net_instance = None
                        network_type = cfg.NETWORK_TYPE
                        
                        if network_type == "single_label":
                            net_instance = net_class(num_classes=cfg.NUM_CLASSES)
                        elif network_type == "image_regression":
                            net_instance = net_class(output_size=cfg.OUTPUT_SIZE)
                        elif network_type == "resnet":
                            # ResNet requires finding the 'BasicBlock' helper class
                            module_name = os.path.basename(species.net_path).replace('.py', '')
                            spec = importlib.util.spec_from_file_location(module_name, species.net_path)
                            module = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(module)
                            
                            block_class = getattr(module, 'BasicBlock', None)
                            if not block_class:
                                print(f"Warning: Could not find 'BasicBlock' class in {species.net_path}")
                                continue
                            
                            net_instance = net_class(
                                img_channels=cfg.IMG_CHANNELS,
                                num_layers=cfg.NUM_LAYERS,
                                block=block_class,
                                num_classes=cfg.NUM_CLASSES
                            )
                        else:
                            print(f"Warning: Unsupported network type {network_type}")
                            continue
                        
                        # Update the species with the loaded network instance
                        species.x = net_instance
                        print(f"SUCCESS: Re-loaded network from {os.path.basename(species.net_path)}")
                        
                    except Exception as e:
                        print(f"Warning: Failed to re-load network from {species.net_path}: {e}")
                        continue
            
            print(f"MAIN: Network re-loading complete. Archive ready for evolutionary phase.")
            return True
        else:
            print("MAIN: Failed to load cache, will regenerate")
    elif not cfg.USE_ARCHIVE_CACHE:
        print(f"\nMAIN: Archive caching is disabled, initializing archive from scratch")
    else:
        print(f"\nMAIN: No valid cache found for {cfg.TASK_TYPE} task, initializing archive from scratch")

    # Temporary pregen analyzer
    class TempPregenAnalyzer: 
        def __init__(self, cfg):
            self.n_niches = cfg.N_NICHES
            self.device = cfg.DEVICE
            self.cfg = cfg
            self.networks = []
            self.descriptors = []
            self.diversity_min = None
            self.diversity_max = None
            self.efficiency_min = None
            self.efficiency_max = None
            self.kdt = None
            self.archive = {}

            
        def _calculate_adaptive_bounds(self):
            if not self.descriptors:
                raise ValueError("No descriptors available for bounds calculation")
            
            diversity_scores = [d[0] for d in self.descriptors]
            efficiency_ratios = [d[1] for d in self.descriptors]
            
            # Calculate original ranges
            self.diversity_min = min(diversity_scores)
            self.diversity_max = max(diversity_scores)
            self.efficiency_min = min(efficiency_ratios)
            self.efficiency_max = max(efficiency_ratios)
            
            # Add 5% padding with minimum 0.01
            diversity_range = self.diversity_max - self.diversity_min
            efficiency_range = self.efficiency_max - self.efficiency_min
            
            diversity_padding = max(diversity_range * self.cfg.BOUNDS_PADDING_PERCENT, diversity_range * self.cfg.MIN_PADDING if diversity_range > 0 else self.cfg.MIN_PADDING) 
            efficiency_padding = max(efficiency_range * self.cfg.BOUNDS_PADDING_PERCENT, efficiency_range * self.cfg.MIN_PADDING if efficiency_range > 0 else self.cfg.MIN_PADDING) 
            
            self.diversity_min = max(0, self.diversity_min - diversity_padding)
            self.diversity_max = min(1.0, self.diversity_max + diversity_padding)
            self.efficiency_min = max(0, self.efficiency_min - efficiency_padding)
            self.efficiency_max = self.efficiency_max + efficiency_padding
            
            # TODO: DELETE these lines after testing that this file works
            print(f"DEBUG: Original diversity range: [{min(diversity_scores):.4f}, {max(diversity_scores):.4f}]")
            print(f"DEBUG: Original efficiency range: [{min(efficiency_ratios):.4f}, {max(efficiency_ratios):.4f}]")
            print(f"DEBUG: Added {diversity_padding:.4f} diversity padding and {efficiency_padding:.4f} efficiency padding")

        def _setup_cvt_archive(self, cvt_setup_path: str): # TODO: add new cvt_setup_path arg to the method signature
            if self.diversity_min is None or self.diversity_max is None:
                raise ValueError("Bounds have not yet been calculated. Call _calculate_adaptive_bounds() first")
                
            print(f"\nSetting up CVT archive with {self.n_niches} niches")
            
            # bounds dictionary
            self.bounds = {
                'min': [self.diversity_min, self.efficiency_min],
                'max': [self.diversity_max, self.efficiency_max]
            }
            
            # Setup CVT
            original_cwd = os.getcwd()
            cvt_setup_dir = cvt_setup_path
            os.makedirs(cvt_setup_dir, exist_ok=True)
            os.chdir(cvt_setup_dir)
            
            try:
                # Create CVT centroids
                params = cm.default_params
                centroids = cm.cvt(self.n_niches, self.cfg.DIM_MAP, params["cvt_samples"], params["cvt_use_cache"])
                
                # Create KDTree for nearest neighbor search
                self.kdt = KDTree(centroids, leaf_size=30, metric='euclidean')
                
                print(f"SUCCESS: created CVT with {self.n_niches} niches using adaptive bounds")
                print(f"DEBUG: CVT centroids shape: {centroids.shape}")

            except Exception as e:
                print(f"ERROR: Failed to create CVT: {e}")
                raise
            finally:
                os.chdir(original_cwd)

        def _normalize_descriptors(self, diversity_score, efficiency_ratio):
            # Normalize diversity score (already in [0,1] but may need bounds adjustment)
            if self.diversity_max == self.diversity_min:
                norm_diversity = 0.5  # Place in middle if no variation
            else:
                norm_diversity = (diversity_score - self.diversity_min) / (self.diversity_max - self.diversity_min)
            
            # Normalize efficiency ratio
            if self.efficiency_max == self.efficiency_min:
                norm_efficiency = 0.5  # Place in middle if no variation
            else:
                norm_efficiency = (efficiency_ratio - self.efficiency_min) / (self.efficiency_max - self.efficiency_min)
            
            # Clamp to [0,1] range
            norm_diversity = np.clip(norm_diversity, 0, 1)
            norm_efficiency = np.clip(norm_efficiency, 0, 1)
            
            return np.array([norm_diversity, norm_efficiency])
        
        def simulate_archive_population(self): 
            print("##### Populating the archive with pregens (simulation)#####")

            for i, (network_data, descriptors) in enumerate(zip(self.networks, self.descriptors)): 
                diversity_score, efficiency_ratio = descriptors
                net_file = network_data["file_path"]
                net_instance = network_data["network"]

                print(f"\n ===== Processing Network {i+1}/{len(self.descriptors)} =====")
                print(f"File: {os.path.basename(net_file)}")
                print(f"Descriptors: Diversity={diversity_score:.4f}, Efficiency={efficiency_ratio:.4f}")

                # Normalize descriptors
                normalized_desc = self._normalize_descriptors(diversity_score, efficiency_ratio) # TODO: Save these in pregen_logs "network_descriptors_logs"
                print(f"DEBUG: Normalized descriptors: [{normalized_desc[0]:.4f}, {normalized_desc[1]:.4f}]")

                # find closest niche
                distances, indices = self.kdt.query([normalized_desc], k=1)
                niche_idx = indices[0][0]
                distance_to_niche = distances[0][0]
                print(f"DEBUG: Closest niche: {niche_idx} (distance: {distance_to_niche:.6f})") # TODO: save these in pregen_logs "network_descriptors_logs" 

                # training the network for fitnesss value
                print(f"Evaluation: training network for {self.cfg.NET_TRAINING_EPOCHS} epochs")

                try: 
                    # Use architecture-specific training functions
                    if self.cfg.NETWORK_TYPE == "resnet":
                        from training.resnet.resnet_training_utils import train_net_on_gpu, train_net_on_cpu, forward_pass_on_gpu, forward_pass_on_cpu
                        eval_fn_forward = forward_pass_on_gpu if self.cfg.DEVICE == "cuda" else forward_pass_on_cpu
                        eval_fn_train = train_net_on_gpu if self.cfg.DEVICE == "cuda" else train_net_on_cpu
                    elif self.cfg.NETWORK_TYPE == "single_label":
                        from training.multi_layer_CNN.single_label_CNN_train_utils import train_net_on_gpu, train_net_on_cpu, forward_pass_on_gpu, forward_pass_on_cpu
                        eval_fn_forward = forward_pass_on_gpu if self.cfg.DEVICE == "cuda" else forward_pass_on_cpu
                        eval_fn_train = train_net_on_gpu if self.cfg.DEVICE == "cuda" else train_net_on_cpu
                    elif self.cfg.NETWORK_TYPE == "image_regression":
                        from training.multi_layer_CNN.image_regression_CNN_train_utils import train_net_on_gpu, train_net_on_cpu, forward_pass_on_gpu, forward_pass_on_cpu
                        eval_fn_forward = forward_pass_on_gpu if self.cfg.DEVICE == "cuda" else forward_pass_on_cpu
                        eval_fn_train = train_net_on_gpu if self.cfg.DEVICE == "cuda" else train_net_on_cpu
                    else:
                        raise ValueError(f"Unsupported network type: {self.cfg.NETWORK_TYPE}")
                    
                    # Run forward pass for inference speed & low-fidelity training
                    _, infer_speed = eval_fn_forward(net_instance, self.cfg.BATCH_SIZE)
                    training_results = eval_fn_train(net_instance, epochs=self.cfg.NET_TRAINING_EPOCHS, lr=self.cfg.LEARNING_RATE, batch_size=self.cfg.BATCH_SIZE, momentum=self.cfg.MOMENTUM)

                    val_loss = training_results['final_val_loss']
                    fitness = val_loss
                    print(f"SUCCESS:Training network ({net_file}) complete, Fitness = {fitness}")

                except Exception as e: 
                    print(f"FAIL:Training network ({net_file}) Failed")
                    # Use a high fitness value to indicate failure
                    fitness = 999

                
                # create species 
                species = to_specie(network_data["network"], fitness, descriptors, net_file)

                # Add to archive with fitness-based competition
                niche_centroid = self.kdt.data[niche_idx]
                hashable_niche = cm.make_hashable(niche_centroid)

                if hashable_niche not in self.archive: 
                    # for empty niche, add the network
                    self.archive[hashable_niche] = species
                    print(f"added to empty niche {niche_idx}")
                else:
                    # niche already occupied (using fitness for competition)
                    existing_species = self.archive[hashable_niche]
                    existing_fitness = existing_species.fitness

                    if fitness < existing_fitness: 
                        self.archive[hashable_niche] = species
                        print(f"REPLACED network in niche {niche_idx}")
                        print(f"Old fitness: {existing_fitness:.4f} -> New fitness: {fitness:.4f}")
                        print(f"Replaced: {os.path.basename(existing_species.net_path)}")
                    else:
                        print(f"NOT ADDED: Worse fitness than existing network")
                        print(f"Existing fitness: {existing_fitness:.4f}, New fitness: {fitness:.4f}") 

            print("ARCHIVE POPULATION RESULTS")
            print(f"{'='*60}")
            print(f"Networks processed: {len(self.descriptors)}")
            print(f"Networks added to empty niches: {len([s for s in self.archive.values() if s.fitness < 999.0])}")
            print(f"Networks replaced existing: {len([s for s in self.archive.values() if s.fitness < 999.0 and s.fitness >= 1.0])}")
            print(f"Total networks in archive: {len(self.archive)}")
            print(f"Archive coverage: {len(self.archive)}/{self.n_niches} ({len(self.archive)/self.n_niches*100:.1f}%)")
            print(f"Note: All networks trained with {self.cfg.NET_TRAINING_EPOCHS} epochs for real fitness values")
            
            return self.archive
        

    def calculate_descriptors(net: nn.Module, cfg) -> Tuple[float, float]:
            """Calculates the raw diversity and efficiency scores for a single network."""
            diversity_score = None
            efficiency_score = None
            try:
                diversity_score = calc_arch_diversity(net, cfg)
                efficiency_score = calc_efficiency(net, cfg)
                return diversity_score, efficiency_score
            
            except Exception as e: 
                print(f"Warning: Could not calculate descriptors. Error: {e}")
                #traceback.print_exc()
                return cfg.DEFAULT_DESCRIPTOR_VALUE, cfg.DEFAULT_DESCRIPTOR_VALUE
                    

    # instantiate temp pregen analyzer
    temp_analyzer = TempPregenAnalyzer(cfg)
    
    # Check if directory exists
    if not os.path.exists(pregen_dir):
        print(f"ERROR: Directory does not exist: {pregen_dir}")
        return False

    # Find all .py files in the directory using simple glob pattern
    if cfg.NETWORK_TYPE == "single_label":
        pattern = os.path.join(pregen_dir, "single_label_*.py")
    elif cfg.NETWORK_TYPE == "image_regression":
        pattern = os.path.join(pregen_dir, "image_regression*.py")
    elif cfg.NETWORK_TYPE == "resnet":
        pattern = os.path.join(pregen_dir, "resnet*.py")
    
    print(f"Using glob pattern: {pattern}")
    network_files = glob.glob(pattern)
    print(f"Found {len(network_files)} network files")

    if len(network_files) == 0:
        print("ERROR: No network files found")
        return False

    # NOTE: There is no need to validate the pregen networks, since they were already validated when they were first generated
    for i, net_file in enumerate(sorted(network_files)):
        print(f"Loading network {i+1}/{len(network_files)}: {os.path.basename(net_file)}")

        try: 
            # net_file already contains the full path from glob.glob()
            net_path = net_file

            # Load the network main class
            net_class = get_main_network_class(net_path)

            if net_class is None:
                print("Failed to instantiate network")
                continue

            # instantiate the network with appropriate parameters
            net_instance = None
            network_type = cfg.NETWORK_TYPE

            if network_type == "single_label":
                net_instance = net_class(num_classes=cfg.NUM_CLASSES)
                print(f"SUCCESS: Created SingleLabelClassCNN instance with {sum(p.numel() for p in net_instance.parameters()):,} parameters")
            
            elif network_type == "image_regression":
                net_instance = net_class(output_size=cfg.OUTPUT_SIZE)
                print(f"SUCCESS: Created ImageRegressionCNN instance with {sum(p.numel() for p in net_instance.parameters()):,} parameters")

            elif network_type == "resnet":
                # ResNet requires finding the 'BasicBlock' helper class
                module_name = os.path.basename(net_path).replace('.py', '')
                spec = importlib.util.spec_from_file_location(module_name, net_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                
                block_class = getattr(module, 'BasicBlock', None)
                if not block_class:
                    raise ValueError("Could not find 'BasicBlock' class (required for ResNet).")

                net_instance = net_class(
                    img_channels=cfg.IMG_CHANNELS,
                    num_layers=cfg.NUM_LAYERS,
                    block=block_class,
                    num_classes=cfg.NUM_CLASSES
                )
                print(f"SUCCESS: Created ResNet instance with {sum(p.numel() for p in net_instance.parameters()):,} parameters")
            
            else:
                # fallback for other unrecognized network types
                raise ValueError(f"Unsupported network_type '{network_type}' in state.")
            
            if net_instance is None: 
                print("failed to instantiate network")
                continue

            # Calculate Descriptors # TODO: Check if we need any sort of normalisation for the values before or after being put into the archive
            diversity_score, efficiency_ratio = calculate_descriptors(net_instance, cfg)
            if diversity_score == None or efficiency_ratio == None: 
                print(f"failed to calculate descriptors for {net_path}")
            
            print(f"SUCCESS: descriptors calculated -> Diversity={diversity_score:.4f}, Efficiency={efficiency_ratio:.4f}")

            descriptors = [diversity_score, efficiency_ratio]

            # Store the network and its descriptors
            temp_analyzer.networks.append({
                'file_path': net_file,
                'network': net_instance,
                'class': net_class,
                'descriptors': descriptors
            })
            temp_analyzer.descriptors.append(descriptors)

        except Exception as e: 
            print(f"Error loading {os.path.basename(net_file)}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n Successfully loaded {len(temp_analyzer.networks)} networks")

    if len(temp_analyzer.networks) == 0:
        print("FAIL: No networks loaded successfully!")
        return False
    
    # Calculate adaptive bounds from loaded networks
    temp_analyzer._calculate_adaptive_bounds()
    
    # Setup CVT archive with adaptive bounds
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cvt_setup_path = os.path.join(project_root, "CVT_setup_data")
    try:
        temp_analyzer._setup_cvt_archive(cvt_setup_path)
    except Exception as e:
        print(f"ERROR: CVT archive setup failed: {e}")
        return False
    
    # Simulate archive population
    archive = temp_analyzer.simulate_archive_population()
    
    # Transfer results to state
    state['descriptor_bounds'] = {
        'diversity_min': temp_analyzer.diversity_min,
        'diversity_max': temp_analyzer.diversity_max,
        'efficiency_min': temp_analyzer.efficiency_min,
        'efficiency_max': temp_analyzer.efficiency_max
    }
    state['kdt'] = temp_analyzer.kdt
    state['nets_archive'] = archive

    # Save to cache for future use (only if caching is enabled)
    if cfg.USE_ARCHIVE_CACHE:
        print(f"\nSaving archive state to cache for {cfg.TASK_TYPE} task")
        cache_success = cache_manager.save_cache(state)
        if cache_success:
            print(f"Successfully cached archive state")
        else:
            print(f"Warning: Failed to cache archive state")
    else:
        print(f"\nArchive caching is disabled, skipping cache save")
    
    print(f"\n Archive successfully initialized with {len(archive)}/{cfg.N_NICHES} niches filled")
    
    return True