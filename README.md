# keyboard-model

A small English language model for on-device keyboard prediction and typo correction, trained from openly licensed text. It's built for a personal fork of HeliBoard ([appleboblin/HeliBoard](https://github.com/appleboblin/HeliBoard)) that adds Zhuyin input, and aims for about 30 MB, small enough to ship inside the app and run on the phone with [llama.cpp](https://github.com/ggml-org/llama.cpp).

Nothing is trained yet. The plan and the research behind it are in [appleboblin/zhuyin-keyboard#5](https://github.com/appleboblin/zhuyin-keyboard/issues/5).

This is a personal project. You're welcome to use it, fork it, and open issues or pull requests, but there's no promise they'll be looked at.

## Licence

The code and the trained model are under the Apache License 2.0 ([LICENSE](LICENSE)). Training data keeps its own licence, listed in `NOTICE` once data is added.
