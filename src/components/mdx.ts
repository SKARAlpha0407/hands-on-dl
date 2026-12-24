/**
 * Every component that lesson and assignment MDX can use without importing it:
 *   <Content components={components} />
 */
import Callout from './Callout.astro';
import Details from './Details.astro';
import Fact from './Fact.astro';
import Figure from './Figure.astro';
import KeyIdea from './KeyIdea.astro';
import Steps from './Steps.astro';
import Table from './Table.astro';
import Term from './Term.astro';
import LabCode from './code/LabCode.astro';
import LabOutput from './code/LabOutput.astro';
import PyRunner from './code/PyRunner.astro';
import Game from './game/Game.astro';
import QuickCheck from './quiz/QuickCheck.astro';

export const components = {
  Callout,
  Details,
  Fact,
  Figure,
  Game,
  KeyIdea,
  LabCode,
  LabOutput,
  PyRunner,
  QuickCheck,
  Steps,
  Term,
  table: Table,
};
