# Third-party notices

This repository integrates selected upstream modules, prompts, and configuration files into a shared evaluation runner. Some files have been adapted for the local execution interface, scoring, or token accounting. The [source inventory](sources/upstream.json) records the upstream repositories, revisions, and package hashes. The [experiment bindings](sources/bindings.json) map each experiment to its implementation and inputs.

The following license and notice files apply to the corresponding third-party material. The repository's root license covers original project code.

| Component | Included material | License and notices |
| --- | --- | --- |
| IFBench | Response generation and instruction checks | [Apache-2.0](external/benchmarks/ifbench/LICENSE) |
| ALFWorld | Domain logic under `configs/alfworld/` | [MIT](configs/alfworld/LICENSE) · [Upstream license](https://github.com/alfworld/alfworld/blob/1558ba46d078279ecb4c5d33a6cdffc96714a2d2/LICENSE) |
| HotpotQA | Scoring utilities | [Apache-2.0](external/benchmarks/hotpotqa/LICENSE.txt) |
| τ²-Bench | Local Python package and evaluation components | [MIT](external/benchmarks/tau2-bench/LICENSE) |
| AppWorld | Experiment configuration and prompts | [Apache-2.0](external/benchmarks/appworld/LICENSE) |
| AdaPlanner | ALFWorld harness material and notebook extracts | [MIT](external/harnesses/adaplanner/LICENSE) |
| IRCoT | Reasoning components and HotpotQA prompt material | [Apache-2.0](external/harnesses/ircot/LICENSE) |
| ReCoMa | Controller components | [Apache-2.0](external/harnesses/recoma/LICENSE) |
| Caveman | Task instruction | [Apache-2.0](external/methods/caveman/LICENSE) · [MIT](external/methods/caveman/LICENSE-MIT) · [Notice](external/methods/caveman/NOTICE) |
| GEPA | Local Python package | [MIT](external/methods/gepa/LICENSE) |
| ACE | Reflection and playbook components | [Apache-2.0](external/methods/ace/LICENSE.txt) |
| RRSI | Search components and templates | [Apache-2.0](external/methods/rrsi/LICENSE) |
| AFlow | Workflow search components | [MIT](external/methods/aflow/LICENSE) |
| HarnessMM | Vendored runtime and learning components | [Apache-2.0](rsi_efficiency/methods/harnessmm/vendor/LICENSE) · [Notice](rsi_efficiency/methods/harnessmm/vendor/NOTICE) |

The pinned benchmark downloads, language resources, model services, and independently installed packages are subject to their respective providers' terms. Review these terms before using or redistributing any of those resources. The frozen task assignments contain identifiers and source metadata. Some harness prompts include examples from upstream projects.
