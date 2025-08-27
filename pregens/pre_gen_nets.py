import os
import sys
import importlib.util
import hashlib
import time
import re
from datetime import datetime
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir)) 
sys.path.insert(0, project_root)

from core.utils import read_python_file, extract_and_validate_code, is_trainable, get_main_network_class
from llm_mutation import openrouter_mutate, codegen_mutate, gemini_mutate, claude_mutate
from prompts import ResNetPrompts, SingleLabelPrompts, ImageRegressionPrompts, get_resnet_full_prompt, get_single_label_full_prompt, get_image_regression_full_prompt
from conf.config import Config

cfg = Config()

def _clean_generated_code(generated_code):
    """
    Clean up generated code by removing markdown formatting and backticks.
    """
    if not generated_code:
        return generated_code
    
    # Remove markdown code block markers
    # Remove ```python, ```, or any other language markers at the beginning
    generated_code = re.sub(r'^```\w*\s*\n?', '', generated_code, flags=re.MULTILINE)
    
    # Remove closing ``` at the end
    generated_code = re.sub(r'\n?```\s*$', '', generated_code, flags=re.MULTILINE)
    
    # Remove any leading/trailing whitespace
    generated_code = generated_code.strip()
    
    return generated_code

def _save_generated_network(cfg, generated_code, prompt, output_dir, file_index) -> tuple[bool, str, str]:

    try: 
        prompt_hash = hashlib.md5(prompt.encode('utf-8')).hexdigest()[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        network_filename = f"{cfg.NETWORK_TYPE}_variant_{file_index:03d}_{prompt_hash}_{timestamp}.py"
        prompt_filename = f"{cfg.NETWORK_TYPE}_variant_{file_index:03d}_{prompt_hash}_{timestamp}_prompt.txt"

        network_path = os.path.join(output_dir, network_filename)
        prompt_path = os.path.join(output_dir, prompt_filename)

        with open(network_path, 'w', encoding='utf-8') as f:
            f.write(f"# Generated {cfg.NETWORK_TYPE} variant {file_index}\n")
            f.write(f"# Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"# Prompt hash: {prompt_hash}\n")
            f.write(f"# Original prompt: {prompt}\n\n")
            f.write(generated_code)

        print(f"SUCCESS: Saved network: {network_filename}")
            
        with open(prompt_path, 'w', encoding='utf-8') as f:
            f.write(f"Generated {cfg.NETWORK_TYPE} Variant {file_index}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"Prompt Hash: {prompt_hash}\n")
            f.write(f"Temperature: {cfg.TEMPERATURE}\n")
            f.write(f"Model: {cfg.MUTATION}\n")
            f.write("="*50 + "\n")
            f.write(prompt)

        print(f"SUCCESS: Saved prompt: {prompt_filename}")

        return True, network_path, prompt_path

    except Exception as e:
        print(f"ERROR: Failed to save network: {e}")
        return False, None, None

def _validate_candidates(cfg, network_path) -> bool: 

    # initialize bool validity and trainability variables
    is_valid = False
    trainable = False
    
    # Extract and validate the code
    try: 
        generated_code = read_python_file(network_path)
        
        # validate the code
        temp_file = network_path + ".temp"
        is_valid = extract_and_validate_code(generated_code, temp_file)

        # Clean up temp file
        if os.path.exists(temp_file):
            os.remove(temp_file)

    except Exception as e:
        print(f"Error validating network with network path: {network_path} error: {e}")

    # Get main Network class
    try: 
        Net_class = get_main_network_class(network_path)
        if Net_class is None:
            raise ValueError("Could not find a valid nn.Module class in the file.")
    except Exception as e:
        print(f"Error getting main network class with network path: {network_path} error: {e}")

    # Instantiate network with appropriate parameters
    try: 
        net_instance = None
        network_type = cfg.NETWORK_TYPE

        if network_type == "single_label":
            net_instance = Net_class(num_classes=cfg.NUM_CLASSES)
            print(f"SUCCESS: Created SingleLabelClassCNN instance with {sum(p.numel() for p in net_instance.parameters()):,} parameters")
        
        elif network_type == "image_regression":
            net_instance = Net_class(output_size=cfg.OUTPUT_SIZE)
            print(f"SUCCESS: Created ImageRegressionCNN instance with {sum(p.numel() for p in net_instance.parameters()):,} parameters")

        elif network_type == "resnet":
            # ResNet requires finding the 'BasicBlock' helper class
            module_name = os.path.basename(network_path).replace('.py', '')
            spec = importlib.util.spec_from_file_location(module_name, network_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            block_class = getattr(module, 'BasicBlock', None)
            if not block_class:
                raise ValueError("Could not find 'BasicBlock' class (required for ResNet).")

            net_instance = Net_class(
                img_channels=cfg.IMG_CHANNELS,
                num_layers=cfg.NUM_LAYERS,
                block=block_class,
                num_classes=cfg.NUM_CLASSES
            )
            print(f"SUCCESS: Created ResNet instance with {sum(p.numel() for p in net_instance.parameters()):,} parameters")
        
        else:
            # fallback for other unrecognized network types
            raise ValueError(f"Unsupported network_type '{network_type}' in state.")
        
    except Exception as e:
        print(f"Error instantiating network with network path: {network_path} error: {e}")

    # validate if the network is trainable
    try: 
        trainable = is_trainable(net_instance, cfg, state= {"network_type": network_type}) 
            
    except Exception as e:
        print(f"Error training network with network path: {network_path} error: {e}")

    if False in [is_valid, trainable]:
        return False
    else:
        return True


def main(): # TODO: Once you're done this file, check if there's a more efficient way than doing if else on the cfg parameters
    """
    main function to generate the list of pregen networks for initial population of the network archive
    """
    
    print("DEBUG: Starting main function")
    print(f"DEBUG: Current working directory: {os.getcwd()}")
    print(f"DEBUG: Config NETWORK_TYPE: {cfg.NETWORK_TYPE}")
    print(f"DEBUG: Config MUTATION: {cfg.MUTATION}")

    # setup output directory
    try: # NOTE: using relative path for output_dir, assuming that this script is in the same folder as the pregens directory
        print("DEBUG: Setting up output directory")
        if cfg.NETWORK_TYPE == "resnet":
            output_dir = "resnet_pregens"
            os.makedirs(output_dir, exist_ok=True)
            print(f"Output directory: {output_dir}")
        elif cfg.NETWORK_TYPE == "single_label":
            output_dir = "single_label_pregens"
            os.makedirs(output_dir, exist_ok=True)
            print(f"Output directory: {output_dir}")
        elif cfg.NETWORK_TYPE == "image_regression":
            output_dir = "image_regression_pregens"
            os.makedirs(output_dir, exist_ok=True)
            print(f"Output directory: {output_dir}")
        else:
            raise ValueError(f"Failed to setup pregen output directories")
    except Exception as e:
        print(f"Error loading base network code: {e}")

    
    try: 
        print("DEBUG: Loading base network code")
        if cfg.NETWORK_TYPE == "resnet":
            base_net_path = os.path.join(project_root, "architectures", "resnet", "ResNet_18.py")
            base_net_code = read_python_file(base_net_path)
        elif cfg.NETWORK_TYPE == "single_label":
            base_net_path = os.path.join(project_root, "architectures", "multi_layer_CNN", "single_label_class_CNN.py")
            base_net_code = read_python_file(base_net_path)
        elif cfg.NETWORK_TYPE == "image_regression":
            base_net_path = os.path.join(project_root, "architectures", "multi_layer_CNN", "image_regression_CNN.py")
            base_net_code = read_python_file(base_net_path)
        else:
            raise ValueError(f"Unsupported network type: {cfg.NETWORK_TYPE}")
        print(f"DEBUG: Successfully loaded base network code from {base_net_path}")
    except Exception as e:
        print(f"Error loading base network code: {e}")

    # Get list of prompts
    print("DEBUG: Getting prompts")
    if cfg.NETWORK_TYPE == "resnet":
        prompts = ResNetPrompts().get_prompts()
    elif cfg.NETWORK_TYPE == "single_label":
        prompts = SingleLabelPrompts().get_prompts()
    elif cfg.NETWORK_TYPE == "image_regression":
        prompts = ImageRegressionPrompts().get_prompts()
    else:
        raise ValueError(f"ERROR: Failed to get prompts unsupported network type: {cfg.NETWORK_TYPE}")
    
    print(f"DEBUG: Got {len(prompts)} prompts")

    successful_saved = 0
    failed_saved = 0
    valid_networks = 0
    non_valid_networks = 0
    failed_api = 0

    # Generate pregen networks
    print("DEBUG: Starting network generation loop")
    for i, instruction_prompt in enumerate(prompts):
        
        print(f"\n[{i+1}/{len(prompts)}] Generating variant with prompt:")
        print(f"  {instruction_prompt[:80]}")

        if cfg.NETWORK_TYPE == "resnet":
            full_prompt = get_resnet_full_prompt(instruction_prompt, base_net_code)
        elif cfg.NETWORK_TYPE == "single_label":
            full_prompt = get_single_label_full_prompt(instruction_prompt, base_net_code)
        elif cfg.NETWORK_TYPE == "image_regression":
            full_prompt = get_image_regression_full_prompt(instruction_prompt, base_net_code)
        else:
            raise ValueError(f"ERROR: Failed to get full prompt unsupported network type: {cfg.NETWORK_TYPE}")
        
        if cfg.MUTATION == "gemini":
            mutation_fn = gemini_mutate
        elif cfg.MUTATION == "claude":
            mutation_fn = claude_mutate
        elif cfg.MUTATION == "openrouter":
            mutation_fn = openrouter_mutate
        elif cfg.MUTATION == "codegen-350M-mono":
            mutation_fn = codegen_mutate
        else:
            raise ValueError(f"ERROR: Failed to get mutation function unsupported mutation LLM: {cfg.MUTATION}")

        # Generate network with LLM
        print(f"DEBUG: Calling mutation function {cfg.MUTATION}")
        generated_code = mutation_fn(prompt=full_prompt, temperature=cfg.TEMPERATURE, cfg=cfg)

        if generated_code in [None, ""]:
            print("Network generation failed")
            failed_api += 1
            continue
        
        # Clean up the generated code
        print("DEBUG: Cleaning generated code")
        generated_code = _clean_generated_code(generated_code)
        print(f"DEBUG: Generated code length after cleaning: {len(generated_code)}")

        # Rate limiting pause between API calls
        if cfg.MUTATION == "gemini" and i < len(prompts) - 1:  # dont pause after the last one
            print("Pausing 3s for API rate limiting")
            time.sleep(3)

        # save the generated network and prompt
        saved, network_path, _ = _save_generated_network(
            cfg, generated_code, instruction_prompt, output_dir, i+1)

        if saved:
            successful_saved += 1
            print(f"SUCCESS: Saved network: {network_path}")

            # validate the generated network
            print(f"Validating generated network")
            # Calculate prompt_hash and timestamp for validation
            prompt_hash = hashlib.md5(instruction_prompt.encode('utf-8')).hexdigest()[:8]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if _validate_candidates(cfg, network_path):
                print(f"SUCCESS: Network validation passed")
                valid_networks += 1
            else:
                print(f"ERROR: Network validation failed")
                non_valid_networks += 1
        else:
            print(f"ERROR: Failed to save network")
            failed_saved += 1

    print(f"\nSummary:")
    print(f"Total saved: {successful_saved + failed_saved}")
    print(f"Successful saved: {successful_saved}")
    print(f"Failed saved: {failed_saved}")
    print(f"Valid networks: {valid_networks}")

if __name__ == "__main__":
    main()