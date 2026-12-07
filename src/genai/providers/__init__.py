"""Provider adapters, one module per provider.

`genai.provider.ProviderFactory` treats every module here whose name does not
start with an underscore as the adapter for the provider of that name, and
imports it only when a client first uses that provider.
"""
