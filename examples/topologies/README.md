# Topologies examples

These examples use primitives for groups of agents.

## Examples

- [Communication](./communication/): durable HTTP channels with a separate
  server process or container. This example does not call a model and needs
  no API key.
- [Swarm](./swarm/): three equal agents that share facts on a channel to find the
  cause of an incident. This example needs `OPENAI_API_KEY`.
- [Swarm review](./swarm_review/): three equal agents that search for a short route.
  A function checks each submitted route and stops the swarm when it accepts one.
  This example needs `OPENAI_API_KEY`.
- [Swarm document](./swarm_document/): three equal agents that discuss a design, divide
  its sections, and review the text of each other until all agree. This example needs
  `OPENAI_API_KEY`.
- [Hierarchical](./hierarchical/): a coordinator and three roles that analyze a
  product test. Each role has its own tools. This example needs `OPENAI_API_KEY`.
- [Harbor swarm quickstart](./harbor_swarm_quickstart/): a swarm on a Harbor task,
  with one container for each peer. This example needs Docker and
  `OPENAI_API_KEY`.
