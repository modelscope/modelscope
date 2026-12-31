# Copyright (c) Alibaba, Inc. and its affiliates.

import argparse
import unittest
from unittest.mock import patch

from modelscope.cli.plugins import PluginsCMD
from modelscope.utils.plugins import PluginsManager


class PluginsCLIArgsTest(unittest.TestCase):

    def build_parser(self):
        parser = argparse.ArgumentParser(prog='modelscope')
        subparsers = parser.add_subparsers(dest='command')
        PluginsCMD.register(subparsers)
        return parser

    def install_with(self, force_update):
        captured = {}

        def fake_pip_command(command, command_args):
            captured['command'] = command
            captured['args'] = list(command_args)
            return 0, None, ['adaseq']

        manager = PluginsManager()
        with patch.object(
                PluginsManager, 'pip_command',
                staticmethod(fake_pip_command)):
            with patch.object(PluginsManager, 'parse_args_info',
                              lambda self, args, options: []):
                with patch.object(PluginsManager, 'update_plugins_file',
                                  lambda self, installed: None):
                    manager.install_plugins(
                        ['adaseq'], force_update=force_update)
        return captured

    def uninstall_with(self, is_yes):
        captured = {}

        def fake_pip_command(command, command_args):
            captured['command'] = command
            captured['args'] = list(command_args)
            return 0, None, ['adaseq']

        manager = PluginsManager()
        with patch.object(
                PluginsManager, 'pip_command',
                staticmethod(fake_pip_command)):
            with patch.object(PluginsManager, 'remove_plugins_from_file',
                              lambda self, args: None):
                manager.uninstall_plugins(['adaseq'], is_yes=is_yes)
        return captured

    def test_force_update_is_a_switch(self):
        parser = self.build_parser()
        args = parser.parse_args(
            ['plugins', 'install', 'adaseq', '--force_update'])
        self.assertIs(args.force_update, True)
        args = parser.parse_args(['plugins', 'install', 'adaseq', '-f'])
        self.assertIs(args.force_update, True)

    def test_force_update_defaults_to_false(self):
        parser = self.build_parser()
        args = parser.parse_args(['plugins', 'install', 'adaseq'])
        self.assertIs(args.force_update, False)

    def test_force_update_passes_upgrade_to_pip(self):
        captured = self.install_with(force_update=True)
        self.assertEqual(captured['command'], 'install')
        self.assertIn('--upgrade', captured['args'])
        # ``-f`` is pip's ``--find-links`` and must not be used as a switch.
        self.assertNotIn('-f', captured['args'])

    def test_install_passes_no_switch_by_default(self):
        captured = self.install_with(force_update=False)
        self.assertNotIn('--upgrade', captured['args'])
        self.assertNotIn('-f', captured['args'])

    def test_uninstall_passes_yes_only_when_asked(self):
        captured = self.uninstall_with(is_yes=False)
        self.assertNotIn('-y', captured['args'])

        captured = self.uninstall_with(is_yes=True)
        self.assertIn('-y', captured['args'])


if __name__ == '__main__':
    unittest.main()
