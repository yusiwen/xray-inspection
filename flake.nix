{
  description = "xray-inspection - 轮胎 X 光质检教程与通用框架（xray inspection book + qif）, built with mdBook";

  inputs = {
    # nixos-unstable is required for mdBook >= 0.5: its book.toml uses
    # `smart-punctuation`, which mdBook 0.4.x refuses to deserialize.
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f (import nixpkgs { inherit system; }));
    in
    {
      formatter = forAllSystems (pkgs: pkgs.nixfmt-rfc-style);

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.mdbook
            pkgs.git
            pkgs.ripgrep
            # The gate needs only the standard library; the labs need four packages.
            # A bare `pkgs.python3` is how `nix develop --command bash scripts/verify.sh`
            # came to fail with `No module named 'cv2'` while the same script passed in
            # the project venv - the shell a human and CI share has to be able to run
            # every step of the gate, or the gate only means something on one machine.
            (pkgs.python3.withPackages (ps: [
              ps.numpy
              ps.opencv4
              ps.pillow
              ps.scikit-image
            ]))
          ];

          shellHook = ''
            echo "dev shell - mdbook $(mdbook --version | sed 's/^mdbook v//') ($(uname -m) $(uname -s))"
            echo "  mdbook serve --open     # live preview at http://localhost:3000"
            echo "  bash scripts/verify.sh  # the whole gate, and the job CI runs"
            echo "  python3 scripts/probe.py  # counts and structural checks"
          '';
        };
      });

      packages = forAllSystems (
        pkgs:
        let
          src = pkgs.lib.cleanSourceWith {
            src = ./.;
            filter =
              path: type:
              let
                base = builtins.baseNameOf (toString path);
              in
              !(builtins.elem base [
                "book"
                "result"
                ".direnv"
                ".git"
                ".DS_Store"
              ]);
          };
        in
        {
          default = pkgs.stdenvNoCC.mkDerivation {
            pname = "xray-inspection";
            version = "unstable";
            inherit src;
            nativeBuildInputs = [ pkgs.mdbook ];
            buildPhase = ''
              runHook preBuild
              mdbook build --dest-dir "$out"
              runHook postBuild
            '';
            dontInstall = true;
          };
        }
      );
    };
}
