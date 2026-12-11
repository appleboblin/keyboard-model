{
  description = "Training text and tokenizer for the keyboard model";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };

          python = pkgs.python313.withPackages (ps: with ps; [
            datasets
            huggingface-hub
            sentencepiece
            pyarrow
            pytest
          ]);
        in
        {
          default = pkgs.mkShell {
            name = "keyboard-model";

            packages = [
              python
              pkgs.git
              pkgs.curl
            ];

            shellHook = ''
              echo "keyboard-model: Python $(python --version 2>&1 | cut -d' ' -f2)"
              echo "Run the tests with: python -m pytest"
            '';
          };
        });
    };
}
