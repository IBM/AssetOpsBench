"""The declaration of the maintenance question-answering adapter."""

COMMANDS = {
    "qa": "CausalDiagnosis.frameworks.IndustryAssetEQA.cli",
}
# No run of the episode driver loads this adapter, so its files stay out of the lists whose files enter the identity of a run
# (harness, episode, scoring) and fall to the list of a framework file that its declaration names in no list.
LISTS = {
    "cluster": ("cluster/",),
}
