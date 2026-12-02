from .abstract import ActorCriticBase
from .rnn import ScannedRNN, ActorCriticRNN
from .cnn import ActorCriticCNN
from jaxmarl.environments.overcooked_v2.common import get_num_actions


def get_actor_critic(config) -> ActorCriticBase:
    model_config = config["model"]

    match model_config["TYPE"]:
        case "RNN":
            actor_critic = ActorCriticRNN
        case "CNN":
            actor_critic = ActorCriticCNN
        case _:
            raise NotImplementedError("Only RNN and CNN models are supported.")

    # The action space grows when the env is created with turn_actions.
    env_kwargs = config.get("env", {}).get("ENV_KWARGS", {})

    return actor_critic(
        get_num_actions(env_kwargs.get("turn_actions", False)),
        config=model_config,
    )


def initialize_carry(config, batch_size: int):
    model_config = config["model"]

    if model_config["TYPE"] == "RNN":
        return ScannedRNN.initialize_carry(batch_size, model_config["GRU_HIDDEN_DIM"])

    return None
