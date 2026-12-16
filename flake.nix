{
  description = "Training text, tokenizer and training for the keyboard model";

  # Pinned to a nixpkgs release whose ROCm PyTorch is in the NixOS binary
  # cache, so entering the shell downloads it instead of compiling for hours.
  # Before moving this pin, run `nix build --dry-run .#devShells.x86_64-linux.default`
  # and check that only small wrappers are listed under "will be built".
  inputs.nixpkgs.url = "https://releases.nixos.org/nixpkgs/nixpkgs-26.11pre1100667.674a2028661e/nixexprs.tar.zst";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          # ROCm (AMD GPUs) exists only on x86_64 Linux; elsewhere PyTorch uses the CPU.
          rocm = system == "x86_64-linux";

          python = pkgs.python313.withPackages (ps: with ps; [
            datasets
            huggingface-hub
            numpy
            sentencepiece
            pyarrow
            pytest
            safetensors
            transformers
            (if rocm then torchWithRocm else torch)
          ]);

          # The phone runs llama.cpp without BLAS; matching it keeps the
          # reference scores on the same path as the app (#43).
          llama-cpp = pkgs.llama-cpp.override { blasSupport = false; };
        in
        {
          default = pkgs.mkShell {
            name = "keyboard-model";

            packages = [
              python
              pkgs.git
              pkgs.curl
              llama-cpp
            ] ++ pkgs.lib.optionals rocm [
              pkgs.rocmPackages.rocminfo
              pkgs.rocmPackages.rocm-smi
            ];

            # llama.cpp's converter ships with its source, not its binary.
            # The binary and the source come from the same pinned nixpkgs
            # revision, so the GGUF format matches llama-cli.
            LLAMA_CPP_SRC = "${llama-cpp.src}";

            shellHook = ''
              echo "keyboard-model: Python $(python --version 2>&1 | cut -d' ' -f2)"
              echo "Run the tests with: python -m pytest"
            '';
          };
        });
    };
}
