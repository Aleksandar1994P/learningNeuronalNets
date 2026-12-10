from .backend import cp
from .constants import ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON
from .model import compute_gradients


def initialize_adam_state(parameters):
    """Create fresh Adam moments for one training run."""
    xp = cp.get_array_module(parameters["embedding"])
    return {
        "step": 0,
        "first_moment": {
            name: xp.zeros_like(value) for name, value in parameters.items()
        },
        "second_moment": {
            name: xp.zeros_like(value) for name, value in parameters.items()
        },
    }

def train_step(
    token_ids,
    parameters,
    pos_embedding_table,
    learning_rate,
):
    """Run one plain gradient-descent step and update parameters."""
    loss, gradients = compute_gradients(token_ids, parameters, pos_embedding_table)
    for name, gradient in gradients.items():
        parameters[name] -= learning_rate * gradient
    return loss


def adam_train_step(
    token_ids,
    parameters,
    pos_embedding_table,
    learning_rate,
    optimizer_state=None,
):
    """Run one Adam step, retaining optimizer moments between calls."""
    loss, gradients = compute_gradients(token_ids, parameters, pos_embedding_table)
    if optimizer_state is None:
        optimizer_state = initialize_adam_state(parameters)

    optimizer_state["step"] += 1
    step = optimizer_state["step"]
    first_moment = optimizer_state["first_moment"]
    second_moment = optimizer_state["second_moment"]
    xp = cp.get_array_module(parameters["embedding"])

    for name, gradient in gradients.items():
        first_moment[name] *= ADAM_BETA1
        first_moment[name] += (1.0 - ADAM_BETA1) * gradient
        second_moment[name] *= ADAM_BETA2
        second_moment[name] += (1.0 - ADAM_BETA2) * gradient * gradient

        corrected_first_moment = first_moment[name] / (1.0 - ADAM_BETA1 ** step)
        corrected_second_moment = second_moment[name] / (1.0 - ADAM_BETA2 ** step)
        parameters[name] -= (
            learning_rate
            * corrected_first_moment
            / (xp.sqrt(corrected_second_moment) + ADAM_EPSILON)
        )

    return loss
