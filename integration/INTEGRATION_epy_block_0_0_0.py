import numpy as np
from gnuradio import gr
import joblib
import os

class blk(gr.sync_block):
    """
    ML Classifier Block (10 features → class 0/1/2)
    Loads model and scaler, processes inputs in batches, and outputs predictions.
    """

    def __init__(self, model_path="", scaler_path="", batch_size=1024, output_type="short"):
        # Detect output type
        output_type = str(output_type).lower()
        if output_type == "short":
            out_sig = [np.int16]
            self.out_type = np.int16
        elif output_type == "int":
            out_sig = [np.int32]
            self.out_type = np.int32
        elif output_type == "float":
            out_sig = [np.float32]
            self.out_type = np.float32
        else:
            out_sig = [np.int16]
            self.out_type = np.int16
            print("[ML Block] Invalid output_type provided. Defaulting to 'short'.")

        gr.sync_block.__init__(
            self,
            name="ML Classifier Block",
            in_sig=[np.float32]*10,
            out_sig=out_sig,
        )

        self.model_path = str(model_path).strip()
        self.scaler_path = str(scaler_path).strip()
        self.batch_size = max(1, int(batch_size))  # Must be at least 1

        self.model = None
        self.scaler = None
        self.model_loaded = False
        self.load_attempted = False
        self.total_samples = 0
        self.error_count = 0

        print("="*50)
        print("[ML Block Initialized]")
        print(f"Model path: {self.model_path}")
        print(f"Scaler path: {self.scaler_path}")
        print(f"Batch size: {self.batch_size}")
        print(f"Output type: {output_type}")
        print("="*50)

        if self.model_path and self.scaler_path:
            self.load_model()
        else:
            print("[ML Block] No model/scaler path provided. Will output zeros.")

    def load_model(self):
        if self.load_attempted:
            return self.model_loaded
        self.load_attempted = True

        try:
            if not os.path.exists(self.model_path):
                print(f"[ML Block] ERROR: Model file not found at: {self.model_path}")
                return False
            if not os.path.exists(self.scaler_path):
                print(f"[ML Block] ERROR: Scaler file not found at: {self.scaler_path}")
                return False

            print("[ML Block] Loading model and scaler...")
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)

            # Validate model
            test = np.zeros((1, 10))
            _ = self.model.predict(self.scaler.transform(test))
            self.model_loaded = True
            print("[ML Block] Model and scaler loaded successfully.")

        except Exception as e:
            print(f"[ML Block] ERROR during model loading: {e}")
            self.model_loaded = False
        return self.model_loaded

    def work(self, input_items, output_items):
        n = len(input_items[0])
        output = output_items[0]

        if not self.model_loaded:
            output[:n] = self.out_type(0)
            return n

        try:
            idx = 0
            while idx < n:
                end = min(idx + self.batch_size, n)
                size = end - idx

                # Build feature matrix (batch)
                batch = np.zeros((size, 10), dtype=np.float32)
                for i in range(10):
                    batch[:, i] = input_items[i][idx:end]

                # Scale features
                scaled = self.scaler.transform(batch)

                # Predict
                pred = self.model.predict(scaled).astype(self.out_type)
                output[idx:end] = pred
                idx = end
                self.total_samples += size

        except Exception as e:
            print(f"[ML Block] ERROR during prediction: {e}")
            self.error_count += 1
            output[:n] = self.out_type(0)

        return n

    def stop(self):
        print("[ML Block] Finished.")
        print(f"Total processed: {self.total_samples}")
        print(f"Total errors: {self.error_count}")
        return True
