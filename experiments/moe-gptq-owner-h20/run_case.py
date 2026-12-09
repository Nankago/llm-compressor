"""Run the measured resident or owner-statistics OneShot harness."""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("ddp", "audit-ddp", "ownership"))
parser.add_argument("--layers", type=int)
options, oneshot_args = parser.parse_known_args()
source = Path(__file__).with_name("resident.py")
text = source.read_text()
if options.mode != "ddp":
    module, modifier = {
        "audit-ddp": ("owner_audit", "AuditGPTQ"),
        "ownership": ("owner_candidate", "ExpertOwnerGPTQ"),
    }[options.mode]
    text = text.replace("    recipe = GPTQModifier(",
        f"    from {module} import {modifier}\n    recipe = {modifier}(", 1)
if options.layers is not None:
    marker = "        with load_quantizable_moe():"
    text = text.replace(marker, f"        config.num_hidden_layers = {options.layers}\n" + marker, 1)
    text = text.replace('args.model, device_map={"": device.index}, dtype=torch.bfloat16,',
        'args.model, config=config, device_map={"": device.index}, dtype=torch.bfloat16,', 1)
sys.argv = [str(source), *oneshot_args]
exec(compile(text, str(source), "exec"), {"__name__": "__main__", "__file__": str(source)})
