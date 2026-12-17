# Using Platonic Manifolds and working with Green Loom

## The research implementation

The first-party code in **v0.17.0**, including the `zero_nn` library, is available
under [Apache 2.0](LICENSE). You can build a commercial product with it and keep
your changes private. Follow the license and notice requirements when you
redistribute it. Later releases do not withdraw those permissions.

The [flagship paper](papers/the_platonic_manifold/main.pdf) and its CPU notebook
describe this implementation. For the exact version, check out the `v0.17.0`
tag and follow the [CPU instructions](README.md#check-the-results-on-a-cpu).

## The production engine

Starting with the planned **v0.18.0** engine, Green Loom will offer newly
developed production code for which it has the necessary rights under two routes.

- **Community use.** The planned license is [AGPL-3.0-only](https://opensource.org/license/agpl-3.0).
  Companies can use it commercially. Distribution carries source and notice
  obligations. If you modify the program and users interact with that version
  remotely over a network, section 13 requires you to offer those users its
  corresponding source at no charge.
- **Negotiated terms.** If you need different permissions for a proprietary
  integration, ask about a separate agreement with the rights holder. An
  agreement covers only the versions and rights it specifies.

The production engine has not yet been released under these terms. Each release
will identify the covered files and include the applicable licenses. Existing
Apache components retain their notices. A version number alone changes no rights.

## Research and data

Unless separately marked, project-authored papers, figures, benchmark summaries
and audits are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit the creators, link the license and identify changes.
[Paper 00](papers/00_platonic_rotation/README.md#license-and-patent) carries a separate
noncommercial notice. Third-party material retains its own terms, including the
[ChEMBL data and derivatives](experiments/zero_nn_e7_frontier/README.md#source-data).
Foundation publishes its [own licensing rules](https://github.com/project-89/Foundation/blob/main/LICENSE).

## Participate

Green Loom welcomes independent replications, bug reports and negative results.
For a research contribution, [open an issue](https://github.com/project-89/platonic-manifolds/issues/new)
with the question, version and smallest example that demonstrates the result.
Keep private data out of public issues.

Before contributing production code, agree with the maintainers on its scope
and the permissions needed for both licensing routes. A pull request alone
does not grant an extra commercial license. Maintainers must verify those
permissions before including contributions in a separately licensed build.

For a paid pilot, integration support or sponsored research, contact
[Michael Sharpe](mailto:m.sharpe@project89.org). Tell us what changes in your
data and how you would measure success. Commercial partnerships help support
the collective's researchers and shared infrastructure. Partners can fund
questions. The research team reports the findings, including negative results.
