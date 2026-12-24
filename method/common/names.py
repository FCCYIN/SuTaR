def model_name(backend, task):
    return f"sutar-{backend}-{task.replace('_', '-')}"
