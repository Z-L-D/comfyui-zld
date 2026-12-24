# Vendored from Asaghon/ComfyUI-Stagehand (MIT, see LICENSE in this folder; commit in UPSTREAM_COMMIT):
# per-token regional LoRAs, caption separation and body-following masks for MOSS-Image and Krea 2.
# Only the engine is vendored (layout, regions, lora_store, bodies, families); its canvas UI and prompt-metadata
# helpers are not. The pack drives it from the Box World planner's BOX_PLAN (box_regions.py).
# Local change: none to the logic; results/outline callbacks to the Stagehand canvas are not wired.
