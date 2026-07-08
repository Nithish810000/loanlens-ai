from reflex.model import train_model
if __name__=="__main__":
    bundle=train_model()
    print("Accuracy:",round(bundle["metrics"]["accuracy"],3))

