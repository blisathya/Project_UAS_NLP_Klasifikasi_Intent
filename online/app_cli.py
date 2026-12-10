from predict import run_once, load_components

if __name__ == "__main__":
    import predict
    predict.__name__  # ensure module context
    exec(open(__file__.replace("app_cli.py", "predict.py")).read())
