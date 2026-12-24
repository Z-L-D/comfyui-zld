"""What differs between the models the canvas works with."""


class Moss:
    """[image tokens][prompt tokens]; trained to read boxes in the prompt."""
    name, title, model_class, first_block = "moss", "MOSS-Image", "MOSSImage", "layers.0."
    text_first = False
    options_at = 0  # transformer_options in the arguments that follow the context

    @staticmethod
    def token_scope(layer):
        """Which tokens run through a layer. None for layers shared by all of them (time, modulation)."""
        if layer.startswith("layers."):
            return "all"
        if layer.startswith("text_embedder."):
            return "text"
        if layer in ("video_embedder", "final_linear_video"):
            return "image"
        return None

    @staticmethod
    def grid(x):
        return x.shape[-2], x.shape[-1]


class Krea2:
    """[prompt tokens][image tokens]; knows no boxes, so the node holds every caption in its place."""
    name, title, model_class, first_block = "krea2", "Krea 2", "Krea2", "blocks.0."
    text_first = True
    options_at = 2

    @staticmethod
    def token_scope(layer):
        if layer.startswith("blocks.") or layer == "last.linear":
            return "all"
        if layer.startswith("txtfusion.layerwise_blocks."):
            return "stack"  # runs on [images * prompt tokens, text encoder layers, channels]
        if layer.startswith(("txtfusion.", "txtmlp.")):
            return "text"
        if layer == "first":
            return "image"
        return None

    @staticmethod
    def grid(x):
        return (x.shape[-2] + 1) // 2, (x.shape[-1] + 1) // 2  # a token is 2x2 latent pixels
