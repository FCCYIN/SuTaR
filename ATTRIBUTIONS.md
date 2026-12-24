# Source Acknowledgements

- `policies/gr00t/` derives from NVIDIA [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T),
  GR00T-N1.7, with tactile conditioning and task-training changes.
- `policies/smolvla/` derives from Hugging Face [LeRobot](https://github.com/huggingface/lerobot),
  version 0.6.1, with tactile conditioning and task-training changes.
- Tactile input preparation follows the T3 sensor encoder and shared-trunk design used in FTP-1.
- The simulation entry point in `deployment/univtac/` follows the UniVTAC evaluation loop
  from [UniVTAC](https://github.com/univtac/UniVTAC).

The original licenses and source copyright notices are retained in each backend.
