package nn;

import tensor.Tensor;

import java.util.ArrayList;
import java.util.List;

public class Sequential extends Module {
    private Module[] modules;

    public Sequential(Module[] modules) {
        this.modules = modules;
    }

    @Override
    public Tensor forward(Tensor input) {
        for (Module module : modules) {
            input = module.forward(input);
        }
        return input;
    }

    @Override
    public List<Tensor> parameters() {
        ArrayList<Tensor> params = new ArrayList<>();
        for (Module module : modules) {
            params.addAll(module.parameters());
        }
        return params;
    }
}
