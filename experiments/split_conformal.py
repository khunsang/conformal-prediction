# %%
import jax
import jax.numpy as jnp

# %%
key = jax.random.key(42)
scores = jax.random.uniform(key, shape=(1000,))

# %%
@jax.jit
def conformal_quantile(scores, alpha):
    n = scores.shape[0]
    k = jnp.ceil((n + 1) * (1 - alpha)).astype(jnp.int32)
    index = jnp.clip(k - 1, 0, n - 1)

    return jnp.where(
        k > n,
        jnp.inf,
        jnp.sort(scores)[index],
    )

# %%
qhat = conformal_quantile(scores, 0.1)
print(qhat)
