# Topologies examples

These examples use primitives for groups of agents.

## Examples

- [Communication](./communication/): durable HTTP channels with a separate
  server process or container. This example does not call a model and needs
  no API key.
- [Swarm](./swarm/): three equal agents that share facts on a channel to find the
  cause of an incident. This example needs `OPENAI_API_KEY`.
- [Harbor swarm quickstart](./harbor_swarm_quickstart/): a swarm on a Harbor task,
  with one container for each peer. This example needs Docker and
  `OPENAI_API_KEY`.
- [Harbor swarm check](./harbor_swarm/): live trials that test timeouts, failed
  peers, and stopped commands. The peers follow a script, so this example needs
  Docker but no API key.
