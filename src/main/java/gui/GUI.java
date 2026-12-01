package gui;

public class GUI {

    private GUI() {
    }

    public static DisplayWindow createWindow(String title) {
        return new DisplayWindow(title);
    }

    public static HardwareWindow createHardwareWindow() {
        return new HardwareWindow();
    }

    // or just x out of the window
    public static void deleteWindow(DisplayWindow window) {
        if (window != null) {
            window.dispose();
        }
    }
}