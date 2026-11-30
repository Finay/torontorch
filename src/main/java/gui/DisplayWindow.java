package gui;

import java.awt.Component;
import java.awt.Dimension;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.lang.reflect.InvocationTargetException;
import javax.swing.*;

public class DisplayWindow {

    private JFrame frame;
    private JPanel content;

    DisplayWindow(String title) {
        runOnEdt(() -> {
            frame = new JFrame(title);
            frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
            frame.setSize(800, 600);
            frame.setMinimumSize(new Dimension(400, 300));
            frame.setLocationByPlatform(true);

            content = new JPanel();
            content.setLayout(new BoxLayout(content, BoxLayout.Y_AXIS));
            content.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));

            frame.setContentPane(new JScrollPane(content));
        });
    }

    public void addComponent(JComponent component) {
        runOnEdt(() -> {
            component.setAlignmentX(Component.LEFT_ALIGNMENT);
            content.add(component);
            content.add(Box.createVerticalStrut(10));

            content.revalidate();
            content.repaint();
        });
    }

    public void show() {
        runOnEdt(() -> frame.setVisible(true));
    }

    public void dispose() {
        runOnEdt(() -> frame.dispose());
    }

    void onClose(Runnable action) {
        runOnEdt(() -> frame.addWindowListener(new WindowAdapter() {
            @Override
            public void windowClosed(WindowEvent e) {
                action.run();
            }
        }));
    }

    protected static void runOnEdt(Runnable action) {
        if (SwingUtilities.isEventDispatchThread()) {
            action.run();
            return;
        }

        try {
            SwingUtilities.invokeAndWait(action);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        } catch (InvocationTargetException e) {
            throw new IllegalStateException(e.getCause());
        }
    }
}