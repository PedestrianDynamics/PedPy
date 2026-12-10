# Contributing

Whether you’re a seasoned developer or new to Python, there are many ways you can contribute to PedPy.
If you’re interested in improving the library’s functionality, we encourage you to get involved in the development process.
Our code base is open source and available on GitHub, so you can easily contribute by submitting pull requests or reporting issues and bugs.
We also welcome feedback on new features or enhancements that you think would be useful.

Fore more information check the Developer Guide on our website: [Developer Guide](https://pedpy.readthedocs.io/latest/developer_guide.html)

## Before you open a pull request

- **Discuss larger changes first:** Anything beyond a trivial fix (e.g., a typo or a small bug fix) must be
  discussed in an [issue](https://github.com/PedestrianDynamics/PedPy/issues) or a
  [GitHub discussion](https://github.com/PedestrianDynamics/PedPy/discussions) and agreed on by a maintainer
  before you open a pull request.
  This applies in particular to submitting multiple pull requests at once (mass PRs).
  Pull requests that were not discussed beforehand may be closed without review.
- **Mark AI-generated code:** We require all commits with AI-generated code to be flagged with a git trailer
  naming the model and the provider's no-reply address, e.g.:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  If the tool you use has no clear no-reply address from the model provider (e.g., GitHub Copilot),
  name both the tool and the model in the trailer and use the tool's address, e.g.:
  `Co-Authored-By: GitHub Copilot (GPT-6.1 Terra) <223556219+Copilot@users.noreply.github.com>`.
  You remain responsible for every line you submit, so review and understand it before opening a pull request.
  Pull requests with unmarked AI-generated code may be closed.
