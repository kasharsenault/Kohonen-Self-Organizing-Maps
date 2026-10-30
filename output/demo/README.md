# T10 - Integration demo results

These files come from the synthetic demo, which connects the data generator,
map initialization, Gaussian neighbourhood, and SOM training loop.

The included run uses `separated_clusters`, 600 observations, an 8 x 8 map,
40 epochs, and seed 6767 for data, weights, and training order.

| File | Contents |
| --- | --- |
| [demo.png](demo.png) | Learned grid over the data and training-error curves |
| [history.csv](history.csv) | Initial errors and one record per epoch, including learning rate and radius |
| `map.npz` | Data, labels, learned weights, grid positions, BMUs, and run metadata |

Run `python -m ksom.demo` from the repository root in the installed project
environment to reproduce the default run. Use `--output output/another-demo`
to keep a different experiment separate. See the [setup instructions](../../README.md#getting-started).
